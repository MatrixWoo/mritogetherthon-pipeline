# Julia environment setup
import Pkg
Pkg.activate("/opt/julia/env")
Pkg.instantiate()

# Download phantom-utils and placenta phantoms from Zenodo
using Downloads
using p7zip_jll

zenodo_base_url = "https://zenodo.org/records/24591782/files"

phantom_utils_dir = joinpath(@__DIR__, "phantom-utils")
phantom_utils_url = "$zenodo_base_url/phantom-utils.zip?download=1"

if !isdir(phantom_utils_dir)
    @info "Downloading phantom-utils..."
    mktempdir() do tmpdir
        zip_path = joinpath(tmpdir, "phantom-utils.zip")
        extract_dir = joinpath(tmpdir, "extracted")
        Downloads.download(phantom_utils_url, zip_path)
        run(pipeline(`$(p7zip_jll.p7zip()) x -y -o$extract_dir $zip_path`, stdout=devnull))
        rm(joinpath(extract_dir, "__MACOSX"); recursive=true, force=true)
        entries = readdir(extract_dir)
        src_dir = (length(entries) == 1 && isdir(joinpath(extract_dir, only(entries)))) ?
            joinpath(extract_dir, only(entries)) : extract_dir
        mv(src_dir, phantom_utils_dir)
    end
    @info "phantom-utils ready at $phantom_utils_dir"
else
    @info "phantom-utils already exists at $phantom_utils_dir"
end

phantoms_dir = let
    direct = normpath(joinpath(@__DIR__, "..", "..", "..", "data", "phantoms"))
    from_team = normpath(joinpath(@__DIR__, "..", "..", "..", "material", "data", "phantoms"))
    if isdir(dirname(direct))
        direct
    elseif isdir(dirname(from_team))
        from_team
    else
        direct
    end
end
mkpath(phantoms_dir)

phantom_files = [
    "ivs.phantom",
    "outer.phantom",
]

for fname in phantom_files
    dest = joinpath(phantoms_dir, fname)
    if !isfile(dest)
        url = "$zenodo_base_url/$fname?download=1"
        tmp_path = dest * ".part"
        @info "Downloading $fname to $phantoms_dir..."
        try
            Downloads.download(url, tmp_path)
            mv(tmp_path, dest; force=true)
        catch
            rm(tmp_path; force=true)
            rethrow()
        end
        @info "$fname ready at $dest"
    else
        @info "$fname already exists at $dest"
    end
end

# Import koma, load phantom helpers, and create KomaUI window
using KomaMRI

# Same names as phantom-utils/setup.jl so the placenta-building cells can be shared.
DIR = phantoms_dir
ROOT = phantom_utils_dir
include(joinpath(phantom_utils_dir, "GaussianKick.jl"))
include(joinpath(phantom_utils_dir, "compile_motion.jl"))
include(joinpath(phantom_utils_dir, "dvf.jl"))

# Workaround for https://github.com/JuliaHealth/KomaMRI.jl/issues/980:
# Motion with SpinRange + Nthreads>1 can view as NoMotion → MethodError in get_spin_coords!.
# Always force Nthreads=1 (re-include safe: delete prior setup.jl methods first).
# Do NOT call KomaMRICore.default_sim_params from the override — that generic
# re-dispatches to this Dict method and stack-overflows.
for m in collect(methods(KomaMRI.KomaMRICore.default_sim_params))
    occursin("setup.jl", string(m.file)) && Base.delete_method(m)
end

function default_sim_params(sim_params::Dict{String,Any}=Dict{String,Any}())
    CoreK = KomaMRI.KomaMRICore
    get!(sim_params, "gpu", true)
    get!(sim_params, "gpu_device", nothing)
    get!(sim_params, "gpu_groupsize_precession", CoreK.DEFAULT_PRECESSION_GROUPSIZE)
    get!(sim_params, "gpu_groupsize_excitation", CoreK.DEFAULT_EXCITATION_GROUPSIZE)
    get!(sim_params, "Nthreads", 1)
    get!(sim_params, "max_block_length", 2 * CoreK.DEFAULT_PRECESSION_GROUPSIZE)
    get!(sim_params, "max_rf_block_length", Inf)
    get!(sim_params, "Δt", 1e-3)
    get!(sim_params, "Δt_rf", 5e-5)
    get!(sim_params, "preserve_samples", (:gradients, :rf_center))
    get!(sim_params, "sim_method", Bloch())
    get!(sim_params, "freq_in_phase", false)
    get!(sim_params, "precision", "f32")
    get!(sim_params, "return_type", "raw")
    if get(sim_params, "Nthreads", 1) != 1
        @warn "Nthreads forced to 1 (JuliaHealth/KomaMRI.jl#980)" requested=sim_params["Nthreads"] maxlog=1
    end
    sim_params["Nthreads"] = 1
    return sim_params
end

let mod = @__MODULE__
    @eval KomaMRI.KomaMRICore function default_sim_params(sim_params::Dict{String,Any}=Dict{String,Any}())
        return $(mod).default_sim_params(sim_params)
    end
end

uiPort = 9384
uiHost = "0.0.0.0"

# Close any KomaUI window/workspace already listening on uiPort in this session
if !isdefined(@__MODULE__, :_KOMA_UI_WINDOWS)
    _KOMA_UI_WINDOWS = Dict{Int, KomaWindow}()
end

function _close_koma_ui_on_port!(mod::Module, port::Int)
    closed = String[]
    if haskey(_KOMA_UI_WINDOWS, port)
        old_w = pop!(_KOMA_UI_WINDOWS, port)
        if isopen(old_w)
            @info "Closing existing KomaUI window on port $port"
            close(old_w)
            push!(closed, "_KOMA_UI_WINDOWS[$port]")
        end
    end

    for name in names(mod; all=true)
        startswith(string(name), "#") && continue
        isdefined(mod, name) || continue
        val = try
            getfield(mod, name)
        catch
            continue
        end
        if val isa KomaWindow && !isnothing(val.server[]) && val.server[].port == port && isopen(val)
            @info "Closing existing KomaUI window ($name) on port $port"
            close(val)
            push!(closed, string(name))
        elseif val isa KomaWorkspace && val.server.port == port && isopen(val)
            @info "Closing existing KomaWorkspace ($name) on port $port"
            close(val)
            push!(closed, string(name))
        end
    end

    if isdefined(KomaMRI, :Bonito) && isdefined(KomaMRI.Bonito, :SERVER_CLEANUP_TASKS)
        servers = if isdefined(KomaMRI.Bonito, :SERVER_CLEANUP_LOCK)
            lock(KomaMRI.Bonito.SERVER_CLEANUP_LOCK) do
                collect(keys(KomaMRI.Bonito.SERVER_CLEANUP_TASKS))
            end
        else
            collect(keys(KomaMRI.Bonito.SERVER_CLEANUP_TASKS))
        end
        for srv in servers
            if srv.port == port && KomaMRI.Bonito.HTTPServer.isrunning(srv)
                @info "Closing lingering Bonito server on port $port"
                close(srv)
                push!(closed, "Bonito.Server(port=$port)")
            end
        end
    end
    return closed
end

"Best-effort description of the process holding `port` (lsof / ss / fuser)."
function _describe_port_holder(port::Int)
    cmds = [
        `lsof -nP -iTCP:$port -sTCP:LISTEN`,
        `ss -tlnp "( sport = :$port )"`,
        `fuser -v $port/tcp`,
    ]
    for cmd in cmds
        try
            out = strip(read(cmd, String))
            isempty(out) && continue
            return out
        catch
        end
    end
    return ""
end

"True if something is already listening on `port` (via lsof/ss/fuser; no Sockets.jl)."
function _tcp_port_in_use(port::Int)
    return !isempty(_describe_port_holder(port))
end

"Heuristic: holder looks like Julia / KomaUI / Bonito."
function _looks_like_koma_holder(desc::AbstractString)
    d = lowercase(desc)
    return occursin("julia", d) || occursin("koma", d) || occursin("bonito", d)
end

"""
Close KomaUI/Bonito owned by this session on `port`, then require the port to be
free. Bonito would otherwise silently bump to port+1 — we refuse that.
"""
function _require_exact_ui_port!(mod::Module, port::Int)
    closed = _close_koma_ui_on_port!(mod, port)
    # Give the OS a moment to release the bind after close.
    for _ in 1:20
        _tcp_port_in_use(port) || break
        sleep(0.05)
    end
    if !_tcp_port_in_use(port)
        isempty(closed) || @info "Port $port is free after closing: $(join(closed, ", "))"
        return
    end
    desc = _describe_port_holder(port)
    holder = isempty(desc) ? "(could not identify the process; try: lsof -nP -iTCP:$port -sTCP:LISTEN)" : desc
    if _looks_like_koma_holder(holder)
        error("""
Port $port is still taken by another KomaUI / Julia process (not closed from this session).

$holder

Close that KomaUI window / Julia kernel, then re-run setup. This notebook must use port $port exactly (Bonito must not fall back to another port).""")
    else
        error("""
Port $port is in use by something other than KomaUI.

$holder

Free port $port (or stop that service), then re-run setup. This notebook must use port $port exactly.""")
    end
end

_require_exact_ui_port!(@__MODULE__, uiPort)

w = KomaUI(; return_window=true, browser=true, host=uiHost, port=uiPort)
actual_port = w.server[].port
if actual_port != uiPort
    try
        close(w)
    catch
    end
    error("""
KomaUI bound to port $actual_port instead of the required $uiPort.
Bonito auto-selected a free port because $uiPort was unavailable at bind time.
Holder of $uiPort:
$(_describe_port_holder(uiPort))
Free port $uiPort and re-run setup.""")
end
_KOMA_UI_WINDOWS[uiPort] = w
@info "KomaUI listening on the required port" host=uiHost port=uiPort

ui_url = "http://localhost:$(uiPort)/"
if isdefined(Main, :IJulia) && Main.IJulia.inited
    display(MIME("text/html"), """
    <div style="margin: 8px 0;">
      <a href="$ui_url" target="_blank" rel="noopener noreferrer"
         style="display: inline-block; padding: 8px 16px; background: #2a7fb8; color: #fff;
                text-decoration: none; border-radius: 6px; font-weight: 600;">
        Open KomaUI ($ui_url) ↗
      </a>
    </div>
    """)
end

w