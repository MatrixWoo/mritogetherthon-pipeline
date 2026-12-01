"""
Team 25 (Day 1): Diffusion-weighted spin-echo EPI with CHESS fat saturation
===========================================================================

Extends the Day 1 multi-slice DW-SE-EPI sequence (`tools/solution/tut_dw_se_epi_rs.py`)
with:
1. Challenge C3 — spectrally selective chemical-shift fat saturation (CHESS) at
   -3.45 ppm followed by a 3-axis spoiler gradient played before every slice excitation.
2. Multi-volume pipeline export (`stages/sequence/README.md`) — writes a single
   common-TE `sequence.seq` (with `REP`, `SLC`, `NAV`, and `LIN` labels for KomaMRI /
   ISMRMRD) together with FSL-format `bvals` and `bvecs` files for Day 2 simulation.

| fat sat (-3.45 ppm) | fs spoil | 90° | gzr | nav +-+ | diff 1 | delayTE1 | cr | 180° | cr | diff 2 | delayTE2 | pre | EPI echo train |
                                   ^                                              ^                                        ^
                                   |<------------------- TE/2 ------------------->|<---------------- TE/2 ---------------->|

Usage (in the TogetherThon / workshop environment):
    # Single-volume (checked with tools/check_seq.py):
    WORKSHOP_NO_VENV=1 python dw_se_epi_fatsat.py --no-plot

    # Multi-volume Day 1 stage deliverable (writes sequence.seq, bvals, bvecs):
    WORKSHOP_NO_VENV=1 python dw_se_epi_fatsat.py --bvals 0 500 600 700 --te min --out-dir ../outputs/sequence --no-plot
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
    """Build a CHESS fat-saturation RF pulse (-3.45 ppm) and 3-axis spoiler gradients."""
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
    # Apply offset via freq_offset (Hz) rather than freq_ppm so simulators (KomaMRI, MRzero)
    # and all Pulseq interpreters apply it uniformly without double-counting on Pulseq 1.5.
    fat_offset = fat_ppm * 1e-6 * system.gamma * b0
    if abs(fat_offset) == 0:
        raise ValueError('fat_ppm must be non-zero for spectral fat saturation')

    bw_hz = 0.45 * abs(fat_offset) if bandwidth is None else float(bandwidth)
    if not np.isfinite(bw_hz) or bw_hz <= 0:
        raise ValueError(f'bandwidth must be finite and positive, got {bw_hz}')

    raw_dur = (2.0 / bw_hz) if duration is None else float(duration)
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

    # Gentle 3-axis spoiler (50% max grad/slew) to dephase excited fat magnetization.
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


def _resolve_axis(diff_axis) -> np.ndarray:
    """Resolve `'x'|'y'|'z'` or a 3-element sequence into a unit 3-vector."""
    axis_map = {'x': (1.0, 0.0, 0.0), 'y': (0.0, 1.0, 0.0), 'z': (0.0, 0.0, 1.0)}
    raw = axis_map[diff_axis] if isinstance(diff_axis, str) and diff_axis in axis_map else diff_axis
    vec = np.asarray(raw, dtype=float).ravel()
    if vec.size != 3 or not np.all(np.isfinite(vec)):
        raise ValueError(f'diff_axis must be "x", "y", "z", or a finite 3-vector, got {diff_axis!r}')
    norm = float(np.linalg.norm(vec))
    if norm <= 0:
        raise ValueError('diff_axis must have non-zero norm')
    return vec / norm


def _load_fsl_bvals(path: Path) -> np.ndarray:
    """Load an FSL-format `bvals` file (single row or single column)."""
    raw = np.loadtxt(path, dtype=float)
    if raw.ndim > 1 and not (raw.ndim == 2 and 1 in raw.shape):
        raise ValueError(f'Expected 1D FSL bvals (single row or column), got shape {raw.shape} in {path}')
    return np.atleast_1d(raw).ravel().astype(float)


def _normalise_diff_protocol(
    b_values,
    b_vecs=None,
    *,
    default_axis='x',
    cycle_dirs=False,
    bvecs_layout: str = 'auto',
):
    """Validate and normalise `(b_values, b_vecs)` to `(n_vols,)` and `(n_vols, 3)`.

    Parameters
    ----------
    bvecs_layout : {'auto', 'fsl', 'rows'}
        `'fsl'` expects `(3, n_vols)` (FSL convention: 3 lines x N columns);
        `'rows'` expects `(n_vols, 3)`; `'auto'` infers non-square shapes and
        rejects ambiguous `3x3` inputs so orientation is never guessed silently.
    """
    b_raw = np.asarray(b_values, dtype=float)
    if b_raw.ndim > 1 and not (b_raw.ndim == 2 and 1 in b_raw.shape):
        raise ValueError(f'b_values must be 1D, got shape {b_raw.shape}')
    b_arr = np.atleast_1d(b_raw).ravel()
    if b_arr.size == 0 or not (np.all(np.isfinite(b_arr)) and np.all(b_arr >= 0)):
        raise ValueError('b_values must be non-empty finite non-negative numbers')

    cardinals = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    n_vols = len(b_arr)

    if b_vecs is None:
        base_dir = _resolve_axis(default_axis)
        vecs = np.zeros((n_vols, 3), dtype=float)
        dw_count = 0
        for i, bv in enumerate(b_arr):
            if bv > 0:
                vecs[i] = cardinals[dw_count % 3] if cycle_dirs else base_dir
                dw_count += 1
        return b_arr, vecs

    if bvecs_layout not in ('auto', 'fsl', 'rows'):
        raise ValueError(f'bvecs_layout must be "auto", "fsl", or "rows", got {bvecs_layout!r}')

    v_arr = np.asarray(b_vecs, dtype=float)
    if v_arr.ndim == 1:
        if n_vols == 1 and v_arr.size == 3:
            v_arr = v_arr.reshape(1, 3)
        else:
            raise ValueError(f'b_vecs shape {v_arr.shape} incompatible with {n_vols} volumes')
    elif v_arr.ndim == 2:
        if bvecs_layout == 'fsl':
            if v_arr.shape != (3, n_vols):
                raise ValueError(f'FSL b_vecs must have shape (3, {n_vols}), got {v_arr.shape}')
            v_arr = v_arr.T
        elif bvecs_layout == 'rows':
            if v_arr.shape != (n_vols, 3):
                raise ValueError(f'Row-wise b_vecs must have shape ({n_vols}, 3), got {v_arr.shape}')
        else:
            if v_arr.shape == (3, 3) and n_vols == 3:
                raise ValueError(
                    'Ambiguous 3x3 b_vecs array; pass bvecs_layout="fsl" (3 rows x N cols) '
                    'or bvecs_layout="rows" (N rows x 3 cols).'
                )
            if v_arr.shape == (3, n_vols):
                v_arr = v_arr.T
            elif v_arr.shape == (n_vols, 3):
                pass
            else:
                raise ValueError(f'b_vecs shape {v_arr.shape} must be (3, {n_vols}) or ({n_vols}, 3)')
    else:
        raise ValueError(f'b_vecs must be 2D, got shape {v_arr.shape}')

    if not np.all(np.isfinite(v_arr)):
        raise ValueError('b_vecs must contain only finite numbers')

    vecs = np.zeros((n_vols, 3), dtype=float)
    for i, bv in enumerate(b_arr):
        if bv == 0:
            vecs[i] = 0.0
        else:
            norm = float(np.linalg.norm(v_arr[i]))
            if norm <= 0:
                raise ValueError(f'Volume {i} has b={bv:g} > 0 but zero direction vector')
            vecs[i] = v_arr[i] / norm
    return b_arr, vecs


def write_fsl_bvals_bvecs(out_dir: str | Path, b_values, b_vecs):
    """Write FSL-format `bvals` (1 line) and `bvecs` (3 lines: x, y, z)."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    b_arr = np.atleast_1d(np.asarray(b_values, dtype=float)).ravel()
    v_arr = np.asarray(b_vecs, dtype=float)
    if v_arr.shape != (len(b_arr), 3):
        raise ValueError(f'Expected b_vecs shape ({len(b_arr)}, 3), got {v_arr.shape}')

    bvals_file = out_path / 'bvals'
    bvecs_file = out_path / 'bvecs'
    bvals_file.write_text(' '.join(f'{b:g}' for b in b_arr) + '\n', encoding='utf-8')
    lines = [' '.join(f'{v_arr[i, ax]:.6g}' for i in range(len(b_arr))) for ax in range(3)]
    bvecs_file.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return bvals_file, bvecs_file


def _measure_volume_b_matrix(wave, t0: float, tr0: float, te: float, dt: float = 1e-6) -> np.ndarray:
    """Integrate the 3x3 diffusion b-matrix (s/mm^2) from t0 to t0 + te (sign flip at tr0)."""
    tt = np.arange(t0, t0 + te, dt)
    gt = np.array(
        [np.interp(tt, wave[a][0], wave[a][1], left=0.0, right=0.0) if wave[a].size else 0.0 * tt for a in range(3)]
    )
    gt[:, tt > tr0] *= -1.0
    kt = np.cumsum(gt, axis=1) * dt
    return (2.0 * np.pi) ** 2 * (kt @ kt.T) * dt * 1e-6


def verify_multivolume_bvalues(seq: pp.Sequence, b_values, b_vecs, te: float, n_slices: int) -> None:
    """Verify every volume in a multi-volume `.seq` achieves its target b-value along `bvec`."""
    wave = seq.waveforms_and_times()[0]
    _, _, tExc, tRef, _ = seq.calculate_kspace()
    n_vols = len(b_values)
    if len(tExc) != n_vols * n_slices:
        raise RuntimeError(f'Expected {n_vols * n_slices} excitations, got {len(tExc)}')
    if len(tRef) != n_vols * n_slices:
        raise RuntimeError(f'Expected {n_vols * n_slices} refocusing pulses, got {len(tRef)}')

    for iVol in range(n_vols):
        idx0 = iVol * n_slices
        bMat = _measure_volume_b_matrix(wave, float(tExc[idx0]), float(tRef[idx0]), te)
        b_target = float(b_values[iVol])
        if b_target > 0:
            n = np.asarray(b_vecs[iVol], dtype=float)
            n = n / np.linalg.norm(n)
            b_meas = float(n @ bMat @ n)
            tol = max(1.0, 0.02 * b_target)
            if abs(b_meas - b_target) > tol:
                raise RuntimeError(
                    f'Volume {iVol}: measured b={b_meas:.2f} vs target {b_target:g} s/mm^2 (tol ±{tol:.2f})'
                )
            print(f'  [PASS] vol {iVol}: b = {b_meas:.2f} s/mm^2 (target {b_target:g}) along {np.round(n, 3)}')
        else:
            b_trace = float(np.trace(bMat))
            if b_trace >= 5.0:
                raise RuntimeError(f'Volume {iVol} (b=0): unexpected imaging b={b_trace:.2f} s/mm^2')
            print(f'  [PASS] vol {iVol}: b = 0 baseline (imaging-gradient b = {b_trace:.2f} s/mm^2)')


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
    te: float | str = 47e-3,
    tr: float = 8.0,
    n_reps: int = 1,
    b_value: float = 500,
    diff_axis: str | tuple[float, float, float] | list[float] = 'x',
    # ---- optional multi-volume protocol (overrides b_value / diff_axis / n_reps) ----
    b_values=None,
    b_vecs=None,
    bvecs_layout: str = 'auto',
    cycle_dirs: bool = False,
    export_fsl_dir: str | Path | None = None,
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
    # STEP 1: system limits & volume table
    # ======================================================================================
    multi_vol = b_values is not None
    if multi_vol:
        vol_bvals, vol_bvecs = _normalise_diff_protocol(
            b_values, b_vecs, default_axis=diff_axis, cycle_dirs=cycle_dirs, bvecs_layout=bvecs_layout
        )
        single_dir_def = None
    else:
        if not np.isfinite(b_value) or b_value < 0:
            raise ValueError(f'b_value must be finite and non-negative, got {b_value}')
        d_single = _resolve_axis(diff_axis)
        single_dir_def = d_single
        vol_bvals = np.full(n_reps, float(b_value), dtype=float)
        vol_bvecs = np.tile(d_single if b_value > 0 else np.zeros(3), (n_reps, 1))

    n_vols = len(vol_bvals)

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
    # STEP 8 & 9: common TE (integer raster ticks) & cross-term-calibrated diffusion gradients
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
    teMinNoDiff = 2.0 * max(tExcRefMin, tRefEchoMin)
    print(f'TE min (without diffusion): {teMinNoDiff * 1e3:.2f} ms')

    # Per-axis slew limit applies to each physical axis independently: peak amplitude on the
    # limiting axis is system.max_grad, so the ramp time is identical for cardinal and oblique dirs.
    riseDiffTicks = int(np.ceil(system.max_grad / system.max_slew / rast - 1e-12))
    riseDiff = riseDiffTicks * rast

    def _te_ticks_layout(te_cand: float):
        """Convert candidate TE to exact integer raster-tick gaps and realized echo time."""
        g1_ticks = int(np.round((te_cand / 2.0 - tExcRefMin) / rast))
        g2_ticks = int(np.round((te_cand / 2.0 - tRefEchoMin) / rast))
        d_diff_ticks = min(g1_ticks, g2_ticks)
        g1 = g1_ticks * rast
        g2 = g2_ticks * rast
        t_ref_rel = tExcRefMin + g1
        t_echo_rel = t_ref_rel + tRefEchoMin + g2
        # 2 * t_ref_rel matches check_seq's 180° center check; t_echo_rel matches k=0 echo time.
        return g1_ticks, g2_ticks, d_diff_ticks, t_ref_rel, t_echo_rel

    def _build_bg_k_trajectory(g1_ticks: int, g2_ticks: int):
        """Build 1-slice b=0 background k-space trajectory k_bg(t) (cycles/m) on 1 us grid."""
        tmp = pp.Sequence(system)
        tmp.add_block(rfexc, gz_ex)
        tmp.add_block(gzr_ex)
        if nNav > 0:
            tmp.add_block(navPre)
            for iNav in range(nNav):
                tmp.add_block(ro if iNav % 2 == 0 else roNeg, adc)
            tmp.add_block(navRew)
        if g1_ticks > 0:
            tmp.add_block(pp.make_delay(g1_ticks * rast))
        tmp.add_block(cr)
        tmp.add_block(rfref, gz_ref)
        tmp.add_block(cr)
        if g2_ticks > 0:
            tmp.add_block(pp.make_delay(g2_ticks * rast))
        tmp.add_block(*prePhasers)
        for iLine in range(nYpre + 1):
            roLine = ro if iLine % 2 == 0 else roNeg
            if iLine == 0:
                tmp.add_block(roLine, byUp, adc)
            elif iLine == nYmeas - 1:
                tmp.add_block(roLine, byDown, adc)
            else:
                tmp.add_block(roLine, byDownUp, adc)

        wave = tmp.waveforms_and_times()[0]
        t_ref_rel = tExcRefMin + g1_ticks * rast
        te_rel = t_ref_rel + tRefEchoMin + g2_ticks * rast
        dt = 1e-6
        tt = np.arange(tExc, tExc + te_rel, dt)
        gt = np.array(
            [np.interp(tt, wave[a][0], wave[a][1], left=0.0, right=0.0) if wave[a].size else 0.0 * tt for a in range(3)]
        )
        gt[:, tt > (tExc + t_ref_rel)] *= -1.0
        kt = np.cumsum(gt, axis=1) * dt  # (3, T) cycles/m
        return tt, kt, dt

    def _unit_diff_k_scalar(tt: np.ndarray, g1_ticks: int, d_diff_ticks: int, dt: float) -> np.ndarray:
        """Unit-amplitude (1 Hz/m) Stejskal-Tanner trapezoid pair k(t) (cycles/m per Hz/m)."""
        t_rel = tt - tExc
        t_ref_rel = tExcRefMin + g1_ticks * rast
        t1_start = (dExc - tExc) + dGzr + dNav
        t2_start = t_ref_rel + (dRef - tRef) + dCr
        d_diff = d_diff_ticks * rast
        flat = d_diff - 2.0 * riseDiff

        def _trap_unit(t_arr, t0):
            u = t_arr - t0
            out = np.zeros_like(u)
            m_up = (u >= 0.0) & (u < riseDiff)
            m_fl = (u >= riseDiff) & (u <= riseDiff + flat)
            m_dn = (u > riseDiff + flat) & (u <= d_diff)
            out[m_up] = u[m_up] / riseDiff
            out[m_fl] = 1.0
            out[m_dn] = (d_diff - u[m_dn]) / riseDiff
            return out

        g_u = _trap_unit(t_rel, t1_start) - _trap_unit(t_rel, t2_start)
        return np.cumsum(g_u) * dt

    def _solve_calibrated_g(b_target: float, d_dir: np.ndarray, kt_bg: np.ndarray, ku: np.ndarray, dt: float):
        """Solve exact quadratic b(G) = a*G^2 + c*G + d = b_target including imaging cross-terms."""
        scale = (2.0 * np.pi) ** 2 * dt * 1e-6
        k_bg_proj = d_dir @ kt_bg
        a = float(scale * np.dot(ku, ku))
        c = float(2.0 * scale * np.dot(k_bg_proj, ku))
        d = float(scale * np.dot(k_bg_proj, k_bg_proj))
        g_max = system.max_grad / float(np.max(np.abs(d_dir)))
        b_max_actual = a * g_max * g_max + c * g_max + d
        if b_target <= d:
            return 0.0, b_max_actual, g_max
        disc = c * c - 4.0 * a * (d - b_target)
        if a <= 0.0 or disc < 0.0:
            return np.inf, b_max_actual, g_max
        g_req = (-c + np.sqrt(disc)) / (2.0 * a)
        return float(g_req), float(b_max_actual), float(g_max)

    def _is_te_feasible(te_cand: float):
        """Return (ok, details) checking exact integer-tick timing + cross-term calibrated b."""
        g1_ticks, g2_ticks, d_diff_ticks, t_ref_rel, t_echo_rel = _te_ticks_layout(te_cand)
        if g1_ticks < 0 or g2_ticks < 0:
            return False, None
        has_dw = bool(np.any(vol_bvals > 0))
        if has_dw and (d_diff_ticks < 2 * riseDiffTicks):
            return False, None

        tt, kt_bg, dt = _build_bg_k_trajectory(g1_ticks, g2_ticks)
        ku = _unit_diff_k_scalar(tt, g1_ticks, d_diff_ticks, dt) if has_dw else None
        solved = []
        for b_val, d_dir in zip(vol_bvals, vol_bvecs):
            if b_val <= 0:
                solved.append((0.0, 0.0, 0.0))
            else:
                g_req, b_max_act, g_max = _solve_calibrated_g(b_val, d_dir, kt_bg, ku, dt)
                if g_req > g_max * (1.0 + 1e-9):
                    return False, (b_val, b_max_act)
                solved.append((min(g_req, g_max), b_max_act, g_max))
        return True, (g1_ticks, g2_ticks, d_diff_ticks, t_ref_rel, t_echo_rel, solved)

    def _find_min_te_realized() -> tuple[float, tuple]:
        """Find shortest raster-aligned TE (2*rast = 20 us step) via exponential + binary search."""
        start_half_ticks = max(
            int(np.ceil(tExcRefMin / rast - 1e-12)),
            int(np.ceil(tRefEchoMin / rast - 1e-12)),
        )
        if np.any(vol_bvals > 0):
            start_half_ticks = max(
                start_half_ticks,
                int(np.ceil((max(tExcRefMin, tRefEchoMin) + 2.0 * riseDiff) / rast - 1e-12)),
            )

        ok0, info0 = _is_te_feasible(2.0 * start_half_ticks * rast)
        if ok0:
            return 2.0 * start_half_ticks * rast, info0

        # Exponentially bracket an upper bound, then binary search to the exact minimum tick.
        lo = start_half_ticks
        step = 32
        hi = lo + step
        best_info = None
        while hi <= 50000:
            ok_hi, info_hi = _is_te_feasible(2.0 * hi * rast)
            if ok_hi:
                best_info = info_hi
                break
            lo = hi
            step *= 2
            hi = min(50000, lo + step)
        else:
            raise ValueError('Could not find a feasible TE below 1.0 s for the requested protocol')

        if best_info is None:
            ok_hi, best_info = _is_te_feasible(2.0 * hi * rast)
            if not ok_hi:
                raise ValueError('Could not find a feasible TE below 1.0 s for the requested protocol')

        while lo + 1 < hi:
            mid = (lo + hi) // 2
            ok_mid, info_mid = _is_te_feasible(2.0 * mid * rast)
            if ok_mid:
                hi = mid
                best_info = info_mid
            else:
                lo = mid

        return 2.0 * hi * rast, best_info

    if te is None or (isinstance(te, str) and te.lower() == 'min'):
        te_req, layout_info = _find_min_te_realized()
        g1_ticks, g2_ticks, d_diff_ticks, t_ref_rel, t_echo_rel, solved_vols = layout_info
        te_realized = 2.0 * t_ref_rel
        print(f'auto common TE = {te_realized * 1e3:.3f} ms (shortest TE satisfying all {n_vols} volume(s))')
    else:
        te_req = float(te)
        if not np.isfinite(te_req) or te_req < teMinNoDiff - 1e-9:
            raise ValueError(f'TE = {te_req * 1e3:.2f} ms is too short, minimum is {teMinNoDiff * 1e3:.2f} ms')
        ok_te, info = _is_te_feasible(te_req)
        if not ok_te:
            te_min_need, min_info = _find_min_te_realized()
            te_min_realized = 2.0 * min_info[3]
            extra = ''
            if isinstance(info, tuple) and len(info) == 2:
                extra = f' (b = {info[0]:g} s/mm^2 exceeds max {info[1]:.0f} s/mm^2)'
            raise ValueError(
                f'TE = {te_req * 1e3:.2f} ms is too short{extra}, minimum common TE is {te_min_realized * 1e3:.2f} ms'
            )
        g1_ticks, g2_ticks, d_diff_ticks, t_ref_rel, t_echo_rel, solved_vols = info
        te_realized = 2.0 * t_ref_rel
        if abs(te_realized - te_req) > 1e-6:
            print(f'TE requested {te_req * 1e3:.3f} ms -> raster-realized {te_realized * 1e3:.3f} ms')

    # Precompute diffusion trapezoids & TE delays for every volume (all share identical dSlice)
    gap1_raster = g1_ticks * rast
    gap2_raster = g2_ticks * rast
    dSlice = dFatSat + dExc + dGzr + dNav + gap1_raster + 2 * dCr + dRef + gap2_raster + dPre + nYmeas * dRO

    dDiff_dw = d_diff_ticks * rast
    flatDiff_dw = dDiff_dw - 2.0 * riseDiff
    bigDelta_dw = gap1_raster + 2.0 * dCr + dRef
    vol_specs = []

    for iVol, ((b_val, d_dir), (gDiff, _, _)) in enumerate(zip(zip(vol_bvals, vol_bvecs), solved_vols)):
        diffGrads = []
        if b_val > 0 and gDiff > 0:
            for ch, n_comp in zip('xyz', d_dir):
                if abs(n_comp) > 1e-6:
                    diffGrads.append(
                        pp.make_trapezoid(
                            channel=ch, amplitude=gDiff * n_comp, rise_time=riseDiff, flat_time=flatDiff_dw, system=system
                        )
                    )
            delayTE1 = (g1_ticks - d_diff_ticks) * rast
            delayTE2 = (g2_ticks - d_diff_ticks) * rast
            if (not multi_vol) or iVol < 6 or iVol == n_vols - 1:
                print(
                    f'diffusion vol {iVol}: b = {b_val:g} s/mm^2, dir = {np.round(d_dir, 3)}, '
                    f'G = {gDiff / system.gamma * 1e3:.1f} mT/m, delta = {(riseDiff + flatDiff_dw) * 1e3:.2f} ms, '
                    f'Delta = {bigDelta_dw * 1e3:.2f} ms'
                )
        else:
            delayTE1 = gap1_raster
            delayTE2 = gap2_raster
            if multi_vol:
                print(f'diffusion vol {iVol}: b = 0 baseline (common TE = {te_realized * 1e3:.2f} ms)')

        d_diff_used = dDiff_dw if diffGrads else 0.0
        dSlice_vol = (
            dFatSat + dExc + dGzr + dNav + 2 * d_diff_used + delayTE1 + 2 * dCr + dRef + delayTE2 + dPre + nYmeas * dRO
        )
        if abs(dSlice_vol - dSlice) > 1e-9:
            raise RuntimeError(f'Volume {iVol} dSlice mismatch ({dSlice_vol} vs {dSlice})')
        vol_specs.append((diffGrads, delayTE1, delayTE2))

    # ======================================================================================
    # STEP 10: fill TR delay (accounting for dFatSat per slice; realized raster-aligned TR)
    # ======================================================================================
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
        f'+ {delayTR * 1e3:.2f} ms delay, TR {tr * 1e3:.3f} ms{tr_note}, volumes = {n_vols}'
    )

    # ======================================================================================
    # STEP 11: build the sequence (one volume after the other; sets REP, SLC, NAV, LIN)
    # ======================================================================================
    phaseExc0 = rfexc.phase_offset
    phaseRef0 = rfref.phase_offset
    tCenterExc = pp.calc_rf_center(rfexc)[0]
    tCenterRef = pp.calc_rf_center(rfref)[0]

    for iVol, (diffGrads, delayTE1, delayTE2) in enumerate(vol_specs):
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
                pp.make_label(label='REP', type='SET', value=iVol),
            ]

            # --- navigators (ky = 0, label NAV = True), then rewind kx ---
            if nNav > 0:
                seq.add_block(navPre)
                for iNav in range(nNav):
                    roNav = ro if iNav % 2 == 0 else roNeg
                    if iNav == 0:
                        seq.add_block(
                            roNav,
                            adc,
                            *sliceLabels,
                            pp.make_label(label='NAV', type='SET', value=True),
                            pp.make_label(label='LIN', type='SET', value=0),
                        )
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

            # --- EPI echo train (LIN = 0-based PE grid index: nYmeas-1 down to 0, center at n_y//2) ---
            seq.add_block(*prePhasers)
            for iLine in range(nYmeas):
                roLine = ro if iLine % 2 == 0 else roNeg
                pe_line = (n_y // 2) + (nYpre - iLine)
                lin_lbl = pp.make_label(label='LIN', type='SET', value=pe_line)
                if iLine == 0:
                    seq.add_block(
                        roLine,
                        byUp,
                        adc,
                        *sliceLabels,
                        pp.make_label(label='NAV', type='SET', value=False),
                        lin_lbl,
                    )
                elif iLine == nYmeas - 1:
                    seq.add_block(roLine, byDown, adc, lin_lbl)
                else:
                    seq.add_block(roLine, byDownUp, adc, lin_lbl)

            # --- fill up to TR / n_slices ---
            if delayTR > 0:
                seq.add_block(pp.make_delay(delayTR))

    # ======================================================================================
    # STEP 12: definitions, gating checks (before export!), plots, and export
    # ======================================================================================
    seq.set_definition(key='Name', value='epi_se_rs_fatsat' if fat_sat else 'epi_se_rs')
    seq.set_definition(key='FOV', value=[fovX, fovY, slice_thickness])
    seq.set_definition(key='SliceThickness', value=slice_thickness)
    seq.set_definition(key='NSlices', value=n_slices)
    seq.set_definition(key='SliceGapFactor', value=slice_gap_factor)
    seq.set_definition(key='Nx', value=n_x)
    seq.set_definition(key='Ny', value=n_y)
    seq.set_definition(key='TE', value=te_realized)
    seq.set_definition(key='TR', value=tr_realized)
    seq.set_definition(key='PartialFourier', value=part_fourier)
    seq.set_definition(key='NyMeasured', value=nYmeas)
    seq.set_definition(key='NyBeforeCenter', value=nYpre)
    seq.set_definition(key='RampSampling', value=ramp_sampling)
    seq.set_definition(key='ROduration', value=roDur)
    seq.set_definition(key='NavigatorLines', value=nNav)
    seq.set_definition(key='NVolumes', value=n_vols)
    if multi_vol:
        # BValue reflects volume 0 so single-volume tools (e.g. check_seq.py) stay consistent;
        # full protocol table is stored in BValues and exported to FSL bvals/bvecs.
        seq.set_definition(key='BValue', value=float(vol_bvals[0]))
        seq.set_definition(key='BValues', value=[float(b) for b in vol_bvals])
        if vol_bvals[0] > 0:
            seq.set_definition(key='DiffusionDirection', value=list(vol_bvecs[0]))
    else:
        seq.set_definition(key='BValue', value=float(b_value))
        seq.set_definition(key='DiffusionDirection', value=list(single_dir_def))
    seq.set_definition(key='B0', value=b0)
    seq.set_definition(key='FatSat', value=int(fat_sat))
    if fat_sat:
        seq.set_definition(key='FatSatPPM', value=fat_ppm)
        seq.set_definition(key='FatSatOffsetHz', value=fat_offset)

    # Gate export on timing and multi-volume diffusion checks so invalid files are never written.
    ok, error_report = seq.check_timing()
    if ok:
        print('Timing check passed successfully')
    else:
        msg = '\n'.join(str(e) for e in error_report[:10])
        raise RuntimeError(f'Timing check failed ({len(error_report)} errors):\n{msg}')

    if multi_vol:
        print('\nVerifying multi-volume diffusion waveforms:')
        verify_multivolume_bvalues(seq, vol_bvals, vol_bvecs, te_realized, n_slices)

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

    if export_fsl_dir is not None:
        out_dir = Path(export_fsl_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        seq_path = out_dir / 'sequence.seq'
        if write_seq:
            seq.write(str(seq_path))
            print(f'written: {seq_path}')
        bf, bvf = write_fsl_bvals_bvecs(out_dir, vol_bvals, vol_bvecs)
        print(f'written: {bf}\nwritten: {bvf}')
    elif write_seq:
        Path(seq_filename).parent.mkdir(parents=True, exist_ok=True)
        seq.write(seq_filename)
        print(f'written: {seq_filename}')

    return seq


def _parse_te(val: str) -> float | str:
    if val.lower() == 'min':
        return 'min'
    return float(val)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Build single- or multi-volume DW-SE-EPI with CHESS fat saturation and optional FSL bvals/bvecs.'
    )
    parser.add_argument('--b-value', type=float, default=500.0, help='Single-volume b-value in s/mm^2 (default 500)')
    parser.add_argument(
        '--bvals',
        type=float,
        nargs='+',
        default=None,
        help='Multi-volume b-values in s/mm^2 (e.g. --bvals 0 500 600 700)',
    )
    parser.add_argument('--bvals-file', type=Path, default=None, help='FSL bvals file for multi-volume export')
    parser.add_argument('--bvecs-file', type=Path, default=None, help='Optional FSL bvecs file (3 rows x N cols)')
    parser.add_argument(
        '--cycle-dirs',
        action='store_true',
        help='When --bvecs-file is omitted, cycle x/y/z directions across b > 0 volumes',
    )
    parser.add_argument('--b0', type=float, default=3.0, help='Field strength in Tesla (default 3.0)')
    parser.add_argument('--te', type=_parse_te, default=47e-3, help='Echo time in seconds or "min" (default 0.047)')
    parser.add_argument('--tr', type=float, default=8.0, help='Repetition time in seconds (default 8.0)')
    parser.add_argument('--no-fat-sat', action='store_true', help='Disable CHESS fat saturation')
    parser.add_argument('--no-plot', action='store_true', help='Skip interactive plotting')
    parser.add_argument(
        '--out',
        type=str,
        default=str(ROOT / 'tools' / 'export' / 'team25_dwepi_fatsat.seq'),
        help='Single-volume output .seq path',
    )
    parser.add_argument(
        '--out-dir',
        type=Path,
        default=None,
        help='Directory to write Day 1 stage deliverables: sequence.seq, bvals, and bvecs',
    )
    args = parser.parse_args()

    if args.bvals is not None and args.bvals_file is not None:
        parser.error('Specify at most one of --bvals and --bvals-file')

    is_multivol_cli = (args.bvals is not None) or (args.bvals_file is not None)
    if not is_multivol_cli and (args.bvecs_file is not None or args.cycle_dirs):
        parser.error('--bvecs-file and --cycle-dirs require --bvals or --bvals-file')

    if is_multivol_cli:
        bvals_arg = args.bvals if args.bvals is not None else _load_fsl_bvals(args.bvals_file)
        bvecs_arg = np.loadtxt(args.bvecs_file, dtype=float) if args.bvecs_file is not None else None
        out_dir = args.out_dir if args.out_dir is not None else (ROOT / 'tools' / 'export' / 'multivol')
        main(
            plot=not args.no_plot,
            test_report=True,
            write_seq=True,
            b_values=bvals_arg,
            b_vecs=bvecs_arg,
            bvecs_layout='fsl',
            cycle_dirs=args.cycle_dirs,
            export_fsl_dir=out_dir,
            b0=args.b0,
            te=args.te,
            tr=args.tr,
            fat_sat=not args.no_fat_sat,
        )
        sys.exit(0)

    main(
        plot=not args.no_plot,
        test_report=True,
        write_seq=True,
        seq_filename=args.out,
        export_fsl_dir=args.out_dir,
        b_value=args.b_value,
        b0=args.b0,
        te=args.te,
        tr=args.tr,
        fat_sat=not args.no_fat_sat,
    )
    seq_to_check = (args.out_dir / 'sequence.seq') if args.out_dir is not None else Path(args.out)
    print()
    check_milestone = 4 if args.b_value > 0 else 0
    n_fail = run_check(str(seq_to_check), milestone=check_milestone)
    sys.exit(1 if n_fail else 0)
