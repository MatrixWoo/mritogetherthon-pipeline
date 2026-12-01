#=
Ground-truth 2D deformation vector fields (DVFs) on an imaging grid.

    include("dvf.jl")
    bulk_motion = MotionList(breathing, kicks...)
    dvf = compute_dvf(bulk_motion, (0.256, 0.128), (128, 64), t_dvf)

The grid follows KomaMRI's centred FFT image convention:
  - dim 1 is x, dim 2 is y
  - pixel spacing is Δx = FOVx / Nx, Δy = FOVy / Ny
  - coordinates are (-(N ÷ 2) : (N - 1 - N ÷ 2)) .* (FOV / N), so index
    N ÷ 2 + 1 sits at 0.

Two displacement fields are returned, both in metres and of size (Nx, Ny, Nt):
  - `forward`:  u_fwd(x₀, t) = ϕ_t(x₀) - x₀
                Maps each reference pixel x₀ to its position at time t.
                Unwarps a moving image back to reference:
                I_corr(x₀) = I_t(x₀ + u_fwd(x₀, t)).
  - `backward`: u_bwd(x, t) = ϕ_t⁻¹(x) - x
                Maps each deformed pixel x back to its origin in reference space.
                Warps the reference image forward to time t:
                I_t(x) = I_0(x + u_bwd(x, t)).
=#

using KomaMRIBase

"1D centred FFT pixel coordinates (m) for a field of view `fov` and `n` pixels."
function _axis_coords(fov::Real, n::Integer)
    fov > 0 || throw(ArgumentError("FOV entries must be positive"))
    n > 0 || throw(ArgumentError("Nmatrix entries must be positive integers"))
    Δ = float(fov) / n
    return collect((-(n ÷ 2):(n - 1 - n ÷ 2)) .* Δ)
end

"""
    xs, ys = image_grid(FOV, Nmatrix)

Return the 1D pixel coordinate vectors `(xs, ys)` in metres for `FOV = (FOVx, FOVy)`
and `Nmatrix = (Nx, Ny)`, using the centred FFT convention (`x = 0` at `Nx ÷ 2 + 1`,
`y = 0` at `Ny ÷ 2 + 1`).
"""
function image_grid(FOV::NTuple{2,<:Real}, Nmatrix::NTuple{2,<:Integer})
    return _axis_coords(FOV[1], Nmatrix[1]), _axis_coords(FOV[2], Nmatrix[2])
end

function _validate_grid_motion(motion::Motion)
    motion.spins isa AllSpins || throw(ArgumentError(
        "DVF evaluation requires motions on AllSpins(); exclude SpinRange motions such as flow"
    ))
    return nothing
end

function _validate_grid_motion(motion::MotionList)
    for m in motion.motions
        _validate_grid_motion(m)
    end
    return nothing
end

_validate_grid_motion(::NoMotion) = nothing

# Copy the MotionList container so Koma's `sort_motions!` does not reorder the caller's list.
_dvf_motion_copy(motion::Motion) = motion
_dvf_motion_copy(motion::MotionList{T}) where {T} = MotionList{T}(copy(motion.motions))

"""
    dvf = compute_dvf(motion, FOV, Nmatrix, times; z0=0.0, chunk=32, tol=1e-12, maxiter=50)

Evaluate the ground-truth 2D forward and backward deformation vector fields of
`motion` (`NoMotion`, `Motion`, or `MotionList` defined on `AllSpins()`) on the
imaging grid given by `FOV = (FOVx, FOVy)` (m) and `Nmatrix = (Nx, Ny)` at each
instant in `times` (s).

Returns a `NamedTuple` with:
  - `x`, `y`: 1D pixel coordinate vectors (m) of lengths `Nx`, `Ny`
  - `t`: vector of sample times (s) of length `Nt`
  - `fov`, `nmatrix`, `spacing`: grid metadata (`fov` and `spacing` in m)
  - `forward`: `(dx, dy)`, arrays of size `(Nx, Ny, Nt)` in m
  - `backward`: `(dx, dy)`, arrays of size `(Nx, Ny, Nt)` in m
"""
function compute_dvf(
    motion::Union{NoMotion,Motion,MotionList},
    FOV::NTuple{2,<:Real},
    Nmatrix::NTuple{2,<:Integer},
    times::AbstractVector{<:Real};
    z0::Real=0.0,
    chunk::Integer=32,
    tol::Real=1e-12,
    maxiter::Integer=50,
)
    chunk > 0 || throw(ArgumentError("chunk must be positive"))
    tol > 0 || throw(ArgumentError("tol must be positive"))
    maxiter > 0 || throw(ArgumentError("maxiter must be positive"))
    _validate_grid_motion(motion)

    xs, ys = image_grid(FOV, Nmatrix)
    nx, ny = length(xs), length(ys)
    t_vec = collect(float.(times))
    nt = length(t_vec)
    fov = (float(FOV[1]), float(FOV[2]))
    nmatrix = (Int(Nmatrix[1]), Int(Nmatrix[2]))
    spacing = (fov[1] / nmatrix[1], fov[2] / nmatrix[2])

    dx_fwd = zeros(Float64, nx, ny, nt)
    dy_fwd = zeros(Float64, nx, ny, nt)
    dx_bwd = zeros(Float64, nx, ny, nt)
    dy_bwd = zeros(Float64, nx, ny, nt)

    if motion isa NoMotion || nt == 0
        return (
            x=xs,
            y=ys,
            t=t_vec,
            fov=fov,
            nmatrix=nmatrix,
            spacing=spacing,
            forward=(dx=dx_fwd, dy=dy_fwd),
            backward=(dx=dx_bwd, dy=dy_bwd),
        )
    end

    # Flatten grid in column-major order: dim 1 = x, dim 2 = y.
    x0 = vec(repeat(xs, 1, ny))
    y0 = vec(repeat(permutedims(ys), nx, 1))
    z0_vec = fill(float(z0), nx * ny)

    m = _dvf_motion_copy(motion)
    dx_fwd_flat = reshape(dx_fwd, nx * ny, nt)
    dy_fwd_flat = reshape(dy_fwd, nx * ny, nt)
    dz_fwd_flat = zeros(Float64, nx * ny, nt)

    # Forward DVF: u_fwd(x₀, t) = ϕ_t(x₀) - x₀
    for block in (i:min(i + chunk - 1, nt) for i in 1:chunk:nt)
        t_row = reshape(t_vec[block], 1, :)
        xt, yt, zt = get_spin_coords(m, x0, y0, z0_vec, t_row)
        dx_fwd_flat[:, block] .= xt .- x0
        dy_fwd_flat[:, block] .= yt .- y0
        dz_fwd_flat[:, block] .= zt .- z0_vec
    end

    # Backward DVF: solve ϕ_t(x_est) = x₀ by fixed-point iteration, then u_bwd = x_est - x₀.
    npix = nx * ny
    xt_buf = zeros(Float64, npix, 1)
    yt_buf = zeros(Float64, npix, 1)
    zt_buf = zeros(Float64, npix, 1)
    ux_buf = zeros(Float64, npix, 1)
    uy_buf = zeros(Float64, npix, 1)
    uz_buf = zeros(Float64, npix, 1)
    x_est = similar(x0)
    y_est = similar(y0)
    z_est = similar(z0_vec)
    t_mat = zeros(Float64, 1, 1)

    dx_bwd_flat = reshape(dx_bwd, npix, nt)
    dy_bwd_flat = reshape(dy_bwd, npix, nt)

    for k in 1:nt
        t_mat[1, 1] = t_vec[k]
        # Initial guess from the forward displacement is already exact for rigid translations.
        @inbounds for i in 1:npix
            x_est[i] = x0[i] - dx_fwd_flat[i, k]
            y_est[i] = y0[i] - dy_fwd_flat[i, k]
            z_est[i] = z0_vec[i] - dz_fwd_flat[i, k]
        end

        converged = false
        max_err = Inf
        for _ in 1:maxiter
            KomaMRIBase.get_spin_coords!(
                (xt_buf, yt_buf, zt_buf),
                (ux_buf, uy_buf, uz_buf),
                m, x_est, y_est, z_est, t_mat,
            )
            max_err = 0.0
            @inbounds for i in 1:npix
                ex = x0[i] - xt_buf[i, 1]
                ey = y0[i] - yt_buf[i, 1]
                ez = z0_vec[i] - zt_buf[i, 1]
                x_est[i] += ex
                y_est[i] += ey
                z_est[i] += ez
                err = max(abs(ex), abs(ey), abs(ez))
                if err > max_err
                    max_err = err
                end
            end
            if max_err <= tol
                converged = true
                break
            end
        end

        if !converged
            @warn "backward DVF fixed-point iteration did not reach tol" t=t_vec[k] max_err=max_err tol=tol
        end

        @inbounds for i in 1:npix
            dx_bwd_flat[i, k] = x_est[i] - x0[i]
            dy_bwd_flat[i, k] = y_est[i] - y0[i]
        end
    end

    return (
        x=xs,
        y=ys,
        t=t_vec,
        fov=fov,
        nmatrix=nmatrix,
        spacing=spacing,
        forward=(dx=dx_fwd, dy=dy_fwd),
        backward=(dx=dx_bwd, dy=dy_bwd),
    )
end
