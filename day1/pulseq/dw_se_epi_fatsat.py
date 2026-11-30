"""
Team 25 (Day 1): Diffusion-weighted spin-echo EPI with CHESS fat saturation
===========================================================================

Extends the Day 1 multi-slice DW-SE-EPI sequence (`tools/solution/tut_dw_se_epi_rs.py`)
with Challenge C3 — spectrally selective chemical-shift fat saturation (CHESS)
at -3.45 ppm followed by a spoiler gradient played before every slice excitation:

| fat sat (-3.45 ppm) | fs spoil | 90° | gzr | nav +-+ | diff 1 | delayTE1 | cr | 180° | cr | diff 2 | delayTE2 | pre | EPI echo train |
                                   ^                                              ^                                        ^
                                   |<------------------- TE/2 ------------------->|<---------------- TE/2 ---------------->|

Because fat saturation is played prior to each slice's 90° excitation pulse,
TE and Stejskal-Tanner diffusion weighting are unchanged, while the fat-sat
block duration `dFatSat` is included in each slice's TR budget (`dSlice`).

Usage (in the TogetherThon / workshop environment):
    python dw_se_epi_fatsat.py
    WORKSHOP_NO_VENV=1 python dw_se_epi_fatsat.py --no-plot
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import tools.workshop_env  # noqa: E402,F401

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pypulseq as pp  # noqa: E402
from pypulseq.make_sigpy_pulse import sigpy_n_seq  # noqa: E402

from tools.check_seq import run_check  # noqa: E402
from tools.rf_profile import compare_ref_profiles, show_or_save  # noqa: E402


def make_fat_sat_module(
    system: pp.Opts,
    *,
    b0: float = 3.0,
    fat_ppm: float = -3.45,
    flip_deg: float = 90.0,
    bandwidth: float | None = None,
    duration: float | None = None,
    spoiler_cycles: float = 4.0,
    slice_thickness: float = 3e-3,
):
    """Build a CHESS fat-saturation RF pulse (-3.45 ppm) and 3-axis spoiler gradients.

    Parameters
    ----------
    system : pp.Opts
        Scanner hardware limits.
    b0 : float
        Static magnetic field strength in Tesla (default 3.0 T).
    fat_ppm : float
        Chemical shift of fat relative to water in ppm (default -3.45 ppm).
    flip_deg : float
        Fat-saturation flip angle in degrees (default 90°).
    bandwidth : float or None
        Gaussian pulse bandwidth in Hz. Defaults to `0.45 * |fat_offset|`, which
        gives >99.99% longitudinal water preservation at 0 Hz while saturating fat.
    duration : float or None
        RF pulse duration in seconds (rounded to gradient raster). Defaults to
        `2.0 / bandwidth` (~10.1 ms at 3 T, ~20.2 ms at 1.5 T).
    spoiler_cycles : float
        Phase-winding cycles across `slice_thickness` per spoiler axis (default 4.0).
    slice_thickness : float
        Slice thickness in metres used to size spoiler area.

    Returns
    -------
    rf_fs : SimpleNamespace
        Spectrally selective Gaussian RF saturation pulse (`use='saturation'`).
    fs_spoilers : list[SimpleNamespace]
        Simultaneous spoiler trapezoids on x, y, and z axes.
    fat_offset : float
        Applied frequency offset in Hz.
    """
    for name, val in (
        ('b0', b0),
        ('fat_ppm', fat_ppm),
        ('flip_deg', flip_deg),
        ('spoiler_cycles', spoiler_cycles),
        ('slice_thickness', slice_thickness),
    ):
        if not np.isfinite(val):
            raise ValueError(f'{name} must be finite, got {val}')
    if b0 <= 0:
        raise ValueError(f'b0 must be positive, got {b0}')
    if flip_deg <= 0:
        raise ValueError(f'flip_deg must be positive, got {flip_deg}')
    if spoiler_cycles <= 0:
        raise ValueError(f'spoiler_cycles must be positive, got {spoiler_cycles}')
    if slice_thickness <= 0:
        raise ValueError(f'slice_thickness must be positive, got {slice_thickness}')

    rast = system.grad_raster_time
    # Frequency offset in Hz (applied via freq_offset rather than freq_ppm so
    # simulators like KomaMRI / MRzero and all Pulseq interpreters apply it uniformly
    # without double-counting on Pulseq 1.5 scanners).
    fat_offset = fat_ppm * 1e-6 * system.gamma * b0
    if abs(fat_offset) == 0:
        raise ValueError('fat_ppm must be non-zero for spectral fat saturation')

    bw_hz = 0.45 * abs(fat_offset) if bandwidth is None else float(bandwidth)
    if not np.isfinite(bw_hz) or bw_hz <= 0:
        raise ValueError(f'bandwidth must be finite and positive, got {bw_hz}')

    if duration is None:
        raw_dur = 2.0 / bw_hz
    else:
        raw_dur = float(duration)
    if not np.isfinite(raw_dur) or raw_dur <= 0:
        raise ValueError(f'duration must be finite and positive, got {raw_dur}')
    if raw_dur > 0.1:
        raise ValueError(
            f'Fat-sat pulse duration {raw_dur * 1e3:.1f} ms exceeds 100 ms sanity limit '
            f'(b0={b0:g} T, fat_offset={fat_offset:.2f} Hz, bw={bw_hz:.2f} Hz).'
        )
    dur = float(np.ceil(raw_dur / rast) * rast)

    rf_fs = pp.make_gauss_pulse(
        flip_angle=np.deg2rad(flip_deg),
        duration=dur,
        bandwidth=bw_hz,
        freq_offset=fat_offset,
        delay=system.rf_dead_time,
        use='saturation',
        system=system,
    )

    # Gentle 3-axis spoiler (50% max grad/slew) to dephase excited fat signal
    # with minimal eddy-current / PNS burden.
    spoiler_area = spoiler_cycles / slice_thickness
    fs_spoilers = [
        pp.make_trapezoid(
            channel=ch,
            area=spoiler_area,
            max_grad=0.5 * system.max_grad,
            max_slew=0.5 * system.max_slew,
            system=system,
        )
        for ch in ('x', 'y', 'z')
    ]
    return rf_fs, fs_spoilers, fat_offset


def main(
    plot: bool = True,
    test_report: bool = True,
    write_seq: bool = True,
    seq_filename: str = str(ROOT / 'tools' / 'export' / 'team25_dwepi_fatsat.seq'),
    *,
    # ---- geometry ----
    fov: float | tuple[float, float] = (240e-3, 120e-3),
    n_x: int = 128,
    n_y: int = 64,
    slice_thickness: float = 3e-3,
    n_slices: int = 5,
    slice_gap_factor: float = 3,
    # ---- contrast / timing ----
    te: float = 47e-3,
    tr: float = 8.0,
    n_reps: int = 1,
    b_value: float = 500,
    diff_axis: str | tuple[float, float, float] = 'x',
    # ---- fat suppression (CHESS) ----
    fat_sat: bool = True,
    b0: float = 3.0,
    fat_ppm: float = -3.45,
    fat_sat_flip: float = 90.0,
    fat_sat_bw: float | None = None,
    fat_sat_dur: float | None = None,
    fat_sat_spoiler_cycles: float = 4.0,
    # ---- EPI readout ----
    ramp_sampling: float = 30,
    part_fourier: float = 0.75,
    n_nav: int = 3,
):
    # ======================================================================================
    # STEP 1: system limits
    # ======================================================================================
    system = pp.Opts(
        max_grad=90,
        grad_unit='mT/m',
        max_slew=130,
        slew_unit='T/m/s',
        rf_ringdown_time=100e-6,
        rf_dead_time=100e-6,
        B0=b0,
    )
    seq = pp.Sequence(system)
    rast = system.grad_raster_time

    # ======================================================================================
    # STEP 2: RF pulses (excitation, SLR refocusing, and optional CHESS fat saturation)
    # ======================================================================================
    rfexc, gz_ex, gzr_ex = pp.make_sinc_pulse(
        flip_angle=90 * np.pi / 180,
        duration=3e-3,
        slice_thickness=slice_thickness,
        apodization=0.5,
        time_bw_product=4,
        return_gz=True,
        system=system,
        use='excitation',
    )

    rfref_sinc, gz_ref_sinc, _ = pp.make_sinc_pulse(
        flip_angle=np.pi,
        duration=6e-3,
        phase_offset=np.pi / 2,
        slice_thickness=slice_thickness,
        apodization=0.5,
        time_bw_product=5,
        return_gz=True,
        system=system,
        use='refocusing',
    )

    rfref_slr, gz_ref_slr, _ = sigpy_n_seq(
        flip_angle=np.pi,
        duration=6e-3,
        phase_offset=np.pi / 2,
        slice_thickness=slice_thickness,
        time_bw_product=5,
        system=system,
        return_gz=True,
        pulse_cfg=pp.SigpyPulseOpts(pulse_type='slr', ptype='se'),
        use='refocusing',
        plot=False,
    )

    gzScale = 0.6
    gz_ref_sinc = pp.scale_grad(gz_ref_sinc, gzScale)
    gz_ref_slr = pp.scale_grad(gz_ref_slr, gzScale)

    if plot:
        compare_ref_profiles(
            (rfexc, gz_ex, gzr_ex),
            [(rfref_sinc, gz_ref_sinc, 'sinc 180°'), (rfref_slr, gz_ref_slr, 'SLR 180°')],
            system=system,
            slice_thickness=slice_thickness,
        )
    rfref, gz_ref = rfref_slr, gz_ref_slr

    for name, rf, gz in (
        ('excitation', rfexc, gz_ex),
        ('refocusing sinc', rfref_sinc, gz_ref_sinc),
        ('refocusing SLR', rfref_slr, gz_ref_slr),
    ):
        b1Peak = np.max(np.abs(rf.signal)) / system.gamma
        print(f'{name}: peak B1 = {b1Peak * 1e6:.1f} uT, slice gradient {gz.amplitude / system.gamma * 1e3:.1f} mT/m')
        if b1Peak > 20e-6:
            print(f'  WARNING: {name} pulse exceeds 20 uT')

    # CHESS fat saturation module (spectrally selective -3.45 ppm pulse + 3-axis spoiler)
    rf_fs = None
    fs_spoilers = []
    fat_offset = 0.0
    dFatSat = 0.0
    if fat_sat:
        rf_fs, fs_spoilers, fat_offset = make_fat_sat_module(
            system,
            b0=b0,
            fat_ppm=fat_ppm,
            flip_deg=fat_sat_flip,
            bandwidth=fat_sat_bw,
            duration=fat_sat_dur,
            spoiler_cycles=fat_sat_spoiler_cycles,
            slice_thickness=slice_thickness,
        )
        dFatSat = pp.calc_duration(rf_fs) + pp.calc_duration(*fs_spoilers)
        b1_fs = np.max(np.abs(rf_fs.signal)) / system.gamma
        print(
            f'fat sat (CHESS): B0 = {b0:g} T, offset = {fat_offset:.1f} Hz ({fat_ppm:g} ppm), '
            f'flip = {fat_sat_flip:g}°, RF dur = {rf_fs.shape_dur * 1e3:.2f} ms, '
            f'peak B1 = {b1_fs * 1e6:.2f} uT, spoiler dur = {pp.calc_duration(*fs_spoilers) * 1e3:.2f} ms, '
            f'total module = {dFatSat * 1e3:.2f} ms'
        )

    # ======================================================================================
    # STEP 3: EPI readout (bipolar, continuous, ramp sampling)
    # ======================================================================================
    bwPixel = 1920
    roDur = np.round(1 / bwPixel / rast) * rast

    fovX, fovY = (fov, fov) if np.isscalar(fov) else fov
    xBlip = 1 / fovX
    yBlip = 1 / fovY
    xRO = n_x / fovX

    byDur = 2 * np.sqrt(yBlip / system.max_slew)
    byDur = np.ceil(byDur / rast / 2) * rast * 2
    by = pp.make_trapezoid(channel='y', area=-yBlip, duration=byDur, system=system)
    print(f'blip duration: {byDur * 1e6:.0f} us')

    roFlat = np.round(roDur * (1 - ramp_sampling / 100) / rast) * rast
    sRamp = (roDur - roFlat) / 2
    roAmp = (xRO + system.max_slew * sRamp**2) / roDur
    roRise = max(np.ceil(roAmp / system.max_slew / rast), np.ceil((sRamp + byDur / 2) / rast - 1e-9)) * rast
    roAmp = xRO / (roDur - sRamp**2 / roRise)
    ro = pp.make_trapezoid(channel='x', amplitude=roAmp, rise_time=roRise, flat_time=roFlat, system=system)
    roNeg = pp.scale_grad(ro, -1)
    dRO = pp.calc_duration(ro)
    print(
        f'RO: {roAmp / system.gamma * 1e3:.1f} mT/m, rise {roRise * 1e6:.0f} us, flat {roFlat * 1e6:.0f} us, '
        f'echo spacing {dRO * 1e3:.3f} ms'
    )

    adcSamples = int(np.ceil(roDur / (xBlip / ro.amplitude) / 4)) * 4
    adcDwell = np.floor(roDur / adcSamples * 1e7) * 1e-7
    adc = pp.make_adc(num_samples=adcSamples, dwell=adcDwell, system=system)
    adc.delay = ro.rise_time + ro.flat_time / 2 - adcDwell * adcSamples / 2
    adc.delay = round(adc.delay * 1e6) * 1e-6
    onRamp = max(0, adcSamples * adcDwell - ro.flat_time) / (adcSamples * adcDwell)
    print(f'ADC: {adcSamples} samples, dwell {adcDwell * 1e6:.2f} us, {onRamp * 100:.0f} % on ramps')

    byParts = pp.split_gradient_at(grad=by, time_point=byDur / 2, system=system)
    byUp, byDown, _ = pp.align(right=byParts[0], left=[byParts[1], ro])
    byDownUp = pp.add_gradients((byDown, byUp), system=system)

    # ======================================================================================
    # STEP 4: phase encoding / partial Fourier
    # ======================================================================================
    nYmeas = int(round(part_fourier * n_y))
    nYpost = n_y // 2 + 1
    nYpre = nYmeas - nYpost
    if nYpre < 0:
        raise ValueError(f'part_fourier = {part_fourier} too small, minimum is {nYpost / n_y:.3f}')
    print(f'PE lines: {nYmeas} of {n_y} (partial Fourier {part_fourier}), {nYpre} before k-space center')

    roPre = pp.make_trapezoid(channel='x', area=-ro.area / 2, system=system)
    byPre = None
    if nYpre > 0:
        byPre = pp.make_trapezoid(channel='y', area=nYpre * yBlip, system=system)
        roPre, byPre = pp.align(right=roPre, left=byPre)
        byPre = pp.make_trapezoid(channel='y', area=byPre.area, duration=pp.calc_duration(roPre, byPre), system=system)
    prePhasers = [g for g in (roPre, byPre) if g is not None]

    # ======================================================================================
    # STEP 5: navigators
    # ======================================================================================
    nNav = n_nav
    dNav = 0.0
    if nNav > 0:
        navPre = pp.make_trapezoid(channel='x', area=-ro.area / 2, system=system)
        kxNavEnd = -ro.area / 2 + (nNav % 2) * ro.area
        navRew = pp.make_trapezoid(channel='x', area=-kxNavEnd, system=system)
        dNav = pp.calc_duration(navPre) + nNav * dRO + pp.calc_duration(navRew)

    # ======================================================================================
    # STEP 6: crushers around the refocusing pulse
    # ======================================================================================
    crFactor = 0.5
    crArea = crFactor * gz_ref.area
    cr = pp.make_trapezoid(channel='z', area=crArea, system=system)
    print(
        f'crusher: area {crArea:.0f} 1/m, {cr.amplitude / system.gamma * 1e3:.1f} mT/m, '
        f'rise {cr.rise_time * 1e6:.0f} us, flat {cr.flat_time * 1e6:.0f} us'
    )

    # ======================================================================================
    # STEP 7: slice positions (multi-slice, interleaved)
    # ======================================================================================
    sliceDist = slice_gap_factor * slice_thickness
    iCenter = n_slices // 2
    slicePos = (np.arange(n_slices) - iCenter) * sliceDist
    sliceOrder = list(range(0, n_slices, 2)) + list(range(1, n_slices, 2))
    print(f'slices: {n_slices}, positions {np.round(slicePos * 1e3, 2)} mm, acquisition order {sliceOrder}')

    # ======================================================================================
    # STEP 8: TE timing
    # ======================================================================================
    dExc = pp.calc_duration(rfexc, gz_ex)
    dGzr = pp.calc_duration(gzr_ex)
    dCr = pp.calc_duration(cr)
    dRef = pp.calc_duration(rfref, gz_ref)
    dPre = pp.calc_duration(*prePhasers)

    tExc = rfexc.delay + pp.calc_rf_center(rfexc)[0]
    tRef = rfref.delay + pp.calc_rf_center(rfref)[0]

    tExcRefMin = (dExc - tExc) + dGzr + dNav + dCr + tRef
    tRefEchoMin = (dRef - tRef) + dCr + dPre + (nYpre + 0.5) * dRO
    teMin = 2 * max(tExcRefMin, tRefEchoMin)
    print(f'TE min (without diffusion): {teMin * 1e3:.2f} ms')
    if te < teMin:
        raise ValueError(f'TE = {te * 1e3:.1f} ms is too short, minimum is {teMin * 1e3:.2f} ms')

    # ======================================================================================
    # STEP 9: diffusion gradients (Stejskal-Tanner)
    # ======================================================================================
    diffDir = {'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1)}.get(diff_axis, diff_axis)
    diffDir = np.asarray(diffDir, dtype=float)
    diffDir = diffDir / np.linalg.norm(diffDir)

    gDiffMax = system.max_grad / np.max(np.abs(diffDir))
    riseDiff = np.ceil(gDiffMax / system.max_slew / rast) * rast

    def diffTiming(teX):
        gap1 = teX / 2 - tExcRefMin
        gap2 = teX / 2 - tRefEchoMin
        dDiffLocal = np.floor(min(gap1, gap2) / rast) * rast
        flatDiffLocal = dDiffLocal - 2 * riseDiff
        bigDeltaLocal = gap1 + 2 * dCr + dRef
        return dDiffLocal, flatDiffLocal, bigDeltaLocal

    def bValue(g, rise, flat, bigDelta):
        smallDelta = rise + flat
        b = (2 * np.pi * g) ** 2 * (
            smallDelta**2 * (bigDelta - smallDelta / 3) + rise**3 / 30 - smallDelta * rise**2 / 6
        )
        return b * 1e-6

    diffGrads = []
    dDiff = 0.0
    if b_value > 0:
        dDiff, flatDiff, bigDelta = diffTiming(te)
        bMax = bValue(gDiffMax, riseDiff, flatDiff, bigDelta) if flatDiff >= 0 else 0.0
        if bMax < b_value:
            teNeed = te
            while True:
                teNeed += 1e-4
                _, fD, bD = diffTiming(teNeed)
                if fD >= 0 and bValue(gDiffMax, riseDiff, fD, bD) >= b_value:
                    break
            raise ValueError(
                f'b = {b_value} s/mm^2 not reachable at TE = {te * 1e3:.1f} ms '
                f'(max {bMax:.0f} s/mm^2), minimum TE is {teNeed * 1e3:.1f} ms'
            )
        gDiff = gDiffMax * np.sqrt(b_value / bMax)
        for ch, n in zip('xyz', diffDir):
            if abs(n) > 1e-6:
                diffGrads.append(
                    pp.make_trapezoid(
                        channel=ch, amplitude=gDiff * n, rise_time=riseDiff, flat_time=flatDiff, system=system
                    )
                )
        print(
            f'diffusion: b = {b_value} s/mm^2, dir = {np.round(diffDir, 3)}, '
            f'G = {gDiff / system.gamma * 1e3:.1f} mT/m, delta = {(riseDiff + flatDiff) * 1e3:.2f} ms, '
            f'Delta = {bigDelta * 1e3:.2f} ms'
        )

    # ======================================================================================
    # STEP 10: fill delays (TE and TR, accounting for dFatSat per slice)
    # ======================================================================================
    delayTE1 = np.round((te / 2 - tExcRefMin - dDiff) / rast) * rast
    delayTE2 = np.round((te / 2 - tRefEchoMin - dDiff) / rast) * rast

    dSlice = dFatSat + dExc + dGzr + dNav + 2 * dDiff + delayTE1 + 2 * dCr + dRef + delayTE2 + dPre + nYmeas * dRO
    if tr < n_slices * dSlice:
        raise ValueError(
            f'TR = {tr * 1e3:.1f} ms is too short for {n_slices} slices '
            f'(with fat_sat={fat_sat}), minimum is {n_slices * dSlice * 1e3:.2f} ms'
        )
    delayTR = np.round((tr / n_slices - dSlice) / rast) * rast
    tr_realized = n_slices * (dSlice + delayTR)
    tr_note = f' (realized {tr_realized * 1e3:.3f} ms)' if abs(tr_realized - tr) > 1e-9 else ''
    print(
        f'per slice: {dSlice * 1e3:.2f} ms (incl. {dFatSat * 1e3:.2f} ms fat sat) '
        f'+ {delayTR * 1e3:.2f} ms delay, TR {tr * 1e3:.3f} ms{tr_note}'
    )

    # ======================================================================================
    # STEP 11: build the sequence
    # ======================================================================================
    phaseExc0 = rfexc.phase_offset
    phaseRef0 = rfref.phase_offset
    tCenterExc = pp.calc_rf_center(rfexc)[0]
    tCenterRef = pp.calc_rf_center(rfref)[0]

    for iRep in range(n_reps):
        for iSlice in sliceOrder:
            # --- CHESS fat saturation before every slice excitation ---
            if fat_sat:
                seq.add_block(rf_fs)
                seq.add_block(*fs_spoilers)

            # --- slice position: frequency offset + phase correction ---
            rfexc.freq_offset = gz_ex.amplitude * slicePos[iSlice]
            rfexc.phase_offset = phaseExc0 - 2 * np.pi * rfexc.freq_offset * tCenterExc
            rfref.freq_offset = gz_ref.amplitude * slicePos[iSlice]
            rfref.phase_offset = phaseRef0 - 2 * np.pi * rfref.freq_offset * tCenterRef

            # --- excitation + slice rephaser ---
            seq.add_block(rfexc, gz_ex)
            seq.add_block(gzr_ex)

            sliceLabels = [
                pp.make_label(label='SLC', type='SET', value=iSlice),
                pp.make_label(label='REP', type='SET', value=iRep),
            ]

            # --- navigators (ky = 0, label NAV), then rewind kx ---
            if nNav > 0:
                seq.add_block(navPre)
                for iNav in range(nNav):
                    roNav = ro if iNav % 2 == 0 else roNeg
                    if iNav == 0:
                        seq.add_block(roNav, adc, *sliceLabels, pp.make_label(label='NAV', type='SET', value=True))
                        sliceLabels = []
                    else:
                        seq.add_block(roNav, adc)
                seq.add_block(navRew)

            # --- 1st diffusion gradient ---
            if diffGrads:
                seq.add_block(*diffGrads)
            if delayTE1 > 0:
                seq.add_block(pp.make_delay(delayTE1))

            # --- refocusing with crushers ---
            seq.add_block(cr)
            seq.add_block(rfref, gz_ref)
            seq.add_block(cr)

            # --- 2nd diffusion gradient ---
            if diffGrads:
                seq.add_block(*diffGrads)
            if delayTE2 > 0:
                seq.add_block(pp.make_delay(delayTE2))

            # --- EPI echo train ---
            seq.add_block(*prePhasers)
            for iLine in range(nYmeas):
                roLine = ro if iLine % 2 == 0 else roNeg
                if iLine == 0:
                    seq.add_block(roLine, byUp, adc, *sliceLabels, pp.make_label(label='NAV', type='SET', value=False))
                elif iLine == nYmeas - 1:
                    seq.add_block(roLine, byDown, adc)
                else:
                    seq.add_block(roLine, byDownUp, adc)

            # --- fill up to TR / n_slices ---
            if delayTR > 0:
                seq.add_block(pp.make_delay(delayTR))

    # ======================================================================================
    # STEP 12: checks, plots, definitions, export
    # ======================================================================================
    ok, error_report = seq.check_timing()
    if ok:
        print('Timing check passed successfully')
    else:
        print('Timing check failed. Error listing follows:')
        for e in error_report:
            print(e)

    if test_report:
        print(seq.test_report())

    if plot:
        sp = seq.plot(
            time_range=(0, dSlice),
            time_disp='ms',
            grad_disp='mT/m',
            show_blocks=False,
            plot_now=False,
            stacked=True,
        )
        sp.fig1.set_size_inches(10, 10)
        sp.fig1.tight_layout()

        ktrajAdc, ktraj, _, _, tAdc = seq.calculate_kspace()
        fig, (axT, axK) = plt.subplots(1, 2, figsize=(12, 5))
        axT.plot(tAdc * 1e3, ktrajAdc[0], '.', ms=2, label='kx')
        axT.plot(tAdc * 1e3, ktrajAdc[1], '.', ms=2, label='ky')
        axT.set(xlabel='t [ms]', ylabel='k [1/m]', title='k-space at ADC samples')
        axT.legend()
        axT.grid(True)
        axK.plot(ktraj[0], ktraj[1], 'b-', lw=0.5)
        axK.plot(ktrajAdc[0], ktrajAdc[1], 'r.', ms=2)
        axK.set(xlabel='kx [1/m]', ylabel='ky [1/m]', title='k-space trajectory')
        axK.axis('equal')
        axK.grid(True)
        fig.tight_layout()

        show_or_save('SE-EPI-FatSat')

    seq.set_definition(key='Name', value='epi_se_rs_fatsat' if fat_sat else 'epi_se_rs')
    seq.set_definition(key='FOV', value=[fovX, fovY, slice_thickness])
    seq.set_definition(key='SliceThickness', value=slice_thickness)
    seq.set_definition(key='NSlices', value=n_slices)
    seq.set_definition(key='SliceGapFactor', value=slice_gap_factor)
    seq.set_definition(key='Nx', value=n_x)
    seq.set_definition(key='Ny', value=n_y)
    seq.set_definition(key='TE', value=te)
    seq.set_definition(key='TR', value=tr_realized)
    seq.set_definition(key='PartialFourier', value=part_fourier)
    seq.set_definition(key='NyMeasured', value=nYmeas)
    seq.set_definition(key='NyBeforeCenter', value=nYpre)
    seq.set_definition(key='RampSampling', value=ramp_sampling)
    seq.set_definition(key='ROduration', value=roDur)
    seq.set_definition(key='NavigatorLines', value=nNav)
    seq.set_definition(key='BValue', value=b_value)
    seq.set_definition(key='DiffusionDirection', value=list(diffDir))
    seq.set_definition(key='B0', value=b0)
    seq.set_definition(key='FatSat', value=int(fat_sat))
    if fat_sat:
        seq.set_definition(key='FatSatPPM', value=fat_ppm)
        seq.set_definition(key='FatSatOffsetHz', value=fat_offset)

    if write_seq:
        Path(seq_filename).parent.mkdir(parents=True, exist_ok=True)
        seq.write(seq_filename)
        print(f'written: {seq_filename}')

    return seq


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build multi-slice DW-SE-EPI with CHESS fat saturation.')
    parser.add_argument('--b-value', type=float, default=500.0, help='Diffusion b-value in s/mm^2 (default 500)')
    parser.add_argument('--b0', type=float, default=3.0, help='Field strength in Tesla (default 3.0)')
    parser.add_argument('--te', type=float, default=47e-3, help='Echo time in seconds (default 0.047)')
    parser.add_argument('--tr', type=float, default=8.0, help='Repetition time in seconds (default 8.0)')
    parser.add_argument('--no-fat-sat', action='store_true', help='Disable CHESS fat saturation')
    parser.add_argument('--no-plot', action='store_true', help='Skip interactive plotting')
    parser.add_argument(
        '--out',
        type=str,
        default=str(ROOT / 'tools' / 'export' / 'team25_dwepi_fatsat.seq'),
        help='Output .seq file path',
    )
    args = parser.parse_args()

    main(
        plot=not args.no_plot,
        test_report=True,
        write_seq=True,
        seq_filename=args.out,
        b_value=args.b_value,
        b0=args.b0,
        te=args.te,
        tr=args.tr,
        fat_sat=not args.no_fat_sat,
    )
    print()
    check_milestone = 4 if args.b_value > 0 else 0
    n_fail = run_check(args.out, milestone=check_milestone)
    sys.exit(1 if n_fail else 0)
