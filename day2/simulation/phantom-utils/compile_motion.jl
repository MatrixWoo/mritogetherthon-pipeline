#=
Bake every motion except a flow that carries a cycle_map.

    include("compile_motion.jl")
    motion = compile_motion(placenta.motion, placenta.x, placenta.y, placenta.z; t_start=0.0, t_end=1.0)

The cycle map says which flow particle continues which other flow particle.
That only stays true if the flow is left untouched. Breathing and kicks are
saved apart, as the extra displacement: where a spin ends up with every
motion, minus where the flow alone put it. A phantom that carries the result
no longer needs GaussianKick.jl to be read.
=#

using KomaMRIBase

"Times closer than this are the same sample. It is far below the flow step."
const RENDER_TIME_TOL = 1e-8

"Gap that keeps the state just before a periodic wrap distinct from the wrap."
const RENDER_WRAP_GAP = 1e-6

"A flow whose cycle map names its own particles, so it is not baked into anything else."
keeps_its_cycle_map(motion::Motion) = motion.action isa FlowPath && KomaMRIBase.has_cycle_map(motion)

"""
    motion = compile_motion(motion, x, y, z; t_start, t_end, chunk=32)

Keep each FlowPath that has a cycle map. Bake every other motion, on
`[t_start, t_end]` in seconds, into one path of the displacement it adds on
top of those flows. `x`, `y` and `z` are the rest positions. `chunk` is how
many sample times are evaluated at once.
"""
function compile_motion(motion::Union{NoMotion,Motion,MotionList}, x, y, z; t_start, t_end, chunk::Integer=32)
    t_end > t_start || error("t_end must be greater than t_start")
    chunk > 0 || error("chunk must be positive")
    n = length(x)
    (length(y) == n && length(z) == n) || error("x, y and z must have the same length")
    motion isa NoMotion && return motion
    motions = motion isa Motion ? [motion] : collect(motion.motions)
    kept = filter(keeps_its_cycle_map, motions)
    rest = filter(!keeps_its_cycle_map, motions)
    compiled = compile_remaining(rest, motions, x, y, z, (float(t_start), float(t_end)), n, chunk)
    pieces = Motion[Motion(m.action, m.time, m.spins) for m in kept]
    compiled === nothing || push!(pieces, compiled)
    return pack_motions(pieces)
end

"One motion, a list, or no motion."
function pack_motions(motions)
    isempty(motions) && return NoMotion()
    length(motions) == 1 && return only(motions)
    return MotionList(motions...)
end

"Displacement of all motions minus the displacement of the kept flows."
function compile_remaining(rest, motions, x, y, z, window, nspins, chunk)
    isempty(rest) && return nothing
    columns = [action_columns(m) for m in rest]
    times = sample_times(rest, columns, window)
    kept = filter(keeps_its_cycle_map, motions)
    reference = isempty(kept) ? nothing : motion_copy(pack_motions(kept))
    dx, dy, dz = sample_displacements(x, y, z, motion_copy(pack_motions(motions)), times; reference, chunk)
    as_flow = any(m -> m.action isa FlowPath, rest)
    reset = as_flow ? reset_flags(rest, times, nspins) : nothing
    return baked_motion(dx, dy, dz, reset, times, nothing)
end

"A fresh list, so sampling can sort it without reordering the original."
motion_copy(motion::Motion) = motion
motion_copy(motion::MotionList{T}) where {T} = MotionList{T}(copy(motion.motions))

"FlowPath when the input had one, so spin_reset and cycle_map have a place."
function baked_motion(dx, dy, dz, reset, times, cycle_map)
    unit = collect(range(zero(eltype(times)), one(eltype(times)); length=length(times)))
    curve = TimeCurve(times, unit)
    reset === nothing && return path(dx, dy, dz, curve)
    # flowpath refuses a cycle_map on a non-periodic curve. The map is kept
    # on the action so the curve can be made periodic afterwards.
    return Motion(FlowPath(dx, dy, dz, reset; cycle_map), curve)
end

function rendered_cycle_map(motions, nspins)
    mapped = filter(m -> KomaMRIBase.has_cycle_map(m), motions)
    isempty(mapped) && return nothing
    length(mapped) == 1 || error("compile_motion can keep only one cycle_map")
    return expand_cycle_map(only(mapped), nspins)
end

"Map of every spin. Spins outside the flow keep their own magnetization."
function expand_cycle_map(motion, nspins)
    mapping = motion.action.cycle_map
    rows = spin_rows(motion.spins, nspins)
    if rows isa Colon
        length(mapping) == nspins || error("cycle_map length does not match the phantom")
        return collect(Int, mapping)
    end
    length(mapping) == length(rows) || error("cycle_map length does not match its spins")
    full = collect(1:nspins)
    full[rows] = collect(Int, rows)[mapping]
    return full
end

"Physical times at which column k of a path is reached, once per crossing."
function action_columns(motion::Motion)
    action = motion.action
    action isa Union{Path,FlowPath} || return Vector{Float64}[]
    ncolumns = size(action.dx, 2)
    columns = [Float64[] for _ in 1:ncolumns]
    ncolumns == 1 && return (push!(columns[1], float(motion.time.t_start)); columns)
    t_axis, u_axis = curve_axes(motion.time)
    length(t_axis) == length(u_axis) || error("the time curve axes have different lengths")
    u_columns = collect(range(0.0, 1.0; length=ncolumns))
    for segment in 1:length(t_axis)-1
        t0, t1 = t_axis[segment], t_axis[segment + 1]
        u0, u1 = u_axis[segment], u_axis[segment + 1]
        (t0 == t1 || u0 == u1) && continue
        last = segment == length(t_axis) - 1
        for (column, u) in enumerate(u_columns)
            crosses = u1 > u0 ? (u0 <= u < u1 || (last && u == u1)) :
                                (u1 < u <= u0 || (last && u == u1))
            crosses || continue
            push!(columns[column], t0 + (u - u0) / (u1 - u0) * (t1 - t0))
        end
    end
    if all(isempty, columns)
        for (column, t) in enumerate(range(float(motion.time.t_start), float(motion.time.t_end); length=ncolumns))
            push!(columns[column], t)
        end
    end
    return columns
end

function curve_axes(time::TimeCurve)
    nperiods = time.periods isa AbstractVector ? length(time.periods) : 1
    return collect(float.(KomaMRIBase.times(time))), repeat(collect(float.(time.t_unit)), nperiods)
end

function motion_period(time::TimeCurve)
    return float(sum((time.t_end - time.t_start) .* time.periods))
end

function sample_times(motions, columns, window)
    samples = Float64[]
    anchors = Float64[]
    for (motion, cols) in zip(motions, columns)
        period = motion.time.periodic ? motion_period(motion.time) : nothing
        append!(samples, placed(KomaMRIBase.times(motion.time), window, period))
        for column in cols
            append!(samples, placed(column, window, period))
        end
        motion.action isa FlowPath || continue
        resetting = vec(any(motion.action.spin_reset; dims=1))
        for column in cols[resetting]
            append!(anchors, placed(column, window, period))
        end
    end
    push!(samples, window[1], window[2])
    append!(samples, prewrap_samples(motions, window))
    merged = pin_ends(merge_times(samples, anchors), window[1], window[2])
    length(merged) >= 2 && return merged
    return [merged[1], merged[1] + KomaMRIBase.MIN_RISE_TIME]
end

"Repeat periodic instants into the window. A finite motion contributes its own times."
function placed(base, window, period)
    base = collect(float.(base))
    t0, t1 = window
    out = Float64[]
    if period === nothing
        for time in base
            t0 - RENDER_TIME_TOL <= time <= t1 + RENDER_TIME_TOL && push!(out, time)
        end
        return out
    end
    for time in base
        k0 = ceil(Int, (t0 - time) / period - 1e-9)
        k1 = floor(Int, (t1 - time) / period + 1e-9)
        for k in k0:k1
            sample = time + k * period
            t0 - RENDER_TIME_TOL <= sample <= t1 + RENDER_TIME_TOL && push!(out, sample)
        end
    end
    return out
end

"Instants just before a periodic wrap that falls inside the recorded interval."
function prewrap_samples(motions, window)
    t0, t1 = window
    samples = Float64[]
    for motion in motions
        motion.time.periodic || continue
        period = motion_period(motion.time)
        origin = float(motion.time.t_start)
        k0 = ceil(Int, (t0 - origin) / period - 1e-9)
        k1 = floor(Int, (t1 - origin) / period + 1e-9)
        for k in k0:k1
            boundary = origin + k * period
            t0 + RENDER_TIME_TOL < boundary <= t1 + RENDER_TIME_TOL || continue
            push!(samples, boundary - RENDER_WRAP_GAP)
        end
    end
    return samples
end

function pin_ends(times, t0, t1)
    if isempty(times) || times[1] - t0 > RENDER_TIME_TOL
        pushfirst!(times, t0)
    else
        times[1] = t0
    end
    if t1 - times[end] > RENDER_TIME_TOL
        push!(times, t1)
    else
        times[end] = t1
    end
    return times
end

"Collapse near-duplicate times and keep a reset instant when one is present."
function merge_times(samples, anchors)
    samples = sort!(float.(samples))
    anchors = sort!(float.(anchors))
    merged = eltype(samples)[]
    for time in samples
        if isempty(merged) || time - merged[end] > RENDER_TIME_TOL
            push!(merged, time)
        end
        anchor = findfirst(a -> abs(a - merged[end]) <= RENDER_TIME_TOL, anchors)
        anchor === nothing || (merged[end] = anchors[anchor])
    end
    return merged
end

function sample_displacements(x, y, z, motion, times; reference=nothing, chunk)
    n, nt = length(x), length(times)
    T = eltype(x)
    dx, dy, dz = zeros(T, n, nt), zeros(T, n, nt), zeros(T, n, nt)
    for block in (i:min(i + chunk - 1, nt) for i in 1:chunk:nt)
        samples = reshape(times[block], 1, :)
        xt, yt, zt = get_spin_coords(motion, x, y, z, samples)
        if reference === nothing
            dx[:, block] .= xt .- x
            dy[:, block] .= yt .- y
            dz[:, block] .= zt .- z
        else
            xr, yr, zr = get_spin_coords(reference, x, y, z, samples)
            dx[:, block] .= xt .- xr
            dy[:, block] .= yt .- yr
            dz[:, block] .= zt .- zr
        end
    end
    return dx, dy, dz
end

function reset_flags(motions, times, nspins)
    reset = falses(nspins, length(times))
    for motion in motions
        motion.action isa FlowPath || continue
        stamp_resets!(reset, motion, times)
    end
    return reset
end

function stamp_resets!(reset, motion, times)
    flags = motion.action.spin_reset
    rows = spin_rows(motion.spins, size(reset, 1))
    ncolumns = size(flags, 2)
    (rows isa Colon ? size(reset, 1) : length(rows)) == size(flags, 1) ||
        error("spin_reset does not cover the spins of its motion")
    knots = collect(range(zero(eltype(times)), one(eltype(times)); length=ncolumns))
    units = vec(KomaMRIBase.unit_time(reshape(times, 1, :), motion.time))
    for (sample, unit) in enumerate(units)
        column = min(max(searchsortedfirst(knots, unit) - 1, 1) + 1, ncolumns)
        reset[rows, sample] .|= @view flags[:, column]
    end
    return reset
end

spin_rows(::AllSpins, nspins) = Colon()
spin_rows(spins::SpinRange, nspins) = spins.range
