#=
Activate the phantom-utils Julia project, load the helper scripts, and resolve
the folder where phantoms are read from and written to.

    include("setup.jl")

Defines:
  - `ROOT`: path to the `phantom-utils` folder (`@__DIR__`).
  - `DIR`:  path to the phantoms folder (`../phantoms` in this repository, or
            `material/data/phantoms` when placed at
            `material/handson/day2/simulation/phantom-utils`).
=#

ROOT = @__DIR__

import Pkg
Pkg.activate(ROOT)

using KomaMRIBase, KomaMRIFiles
include(joinpath(ROOT, "GaussianKick.jl"))
include(joinpath(ROOT, "compile_motion.jl"))
include(joinpath(ROOT, "dvf.jl"))

"Directory of every phantom: the inputs and the two results."
function simulation_dir(root)
    parts = splitpath(root)
    if length(parts) >= 4 && parts[end-3:end] == ["handson", "day2", "simulation", "phantom-utils"]
        return normpath(joinpath(root, "..", "..", "..", "..", "data", "phantoms"))
    end
    return normpath(joinpath(root, "..", "phantoms"))
end

DIR = simulation_dir(ROOT)
mkpath(DIR)
