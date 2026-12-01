# Phantom utils

Build the placenta phantom from `ivs.phantom` and `outer.phantom`.

| File | Role |
|---|---|
| `gen-full-placenta.ipynb` | Joins both tissues, adds breathing and kicks, and writes the two placenta phantoms. |
| `setup.jl` | Activates the Julia project, loads the helper scripts (`GaussianKick.jl`, `compile_motion.jl`, `dvf.jl`), and resolves `ROOT` and `DIR`. |
| `GaussianKick.jl` | The kick action. Include this before reading `full-placenta.phantom`. |
| `compile_motion.jl` | Leaves the flow and its cycle map untouched, and stores breathing and kicks as the extra displacement. |
| `dvf.jl` | Evaluates ground-truth 2D forward and backward deformation vector fields (DVFs) of breathing and kicks on an imaging grid `(FOV, Nmatrix)`. |
| `Project.toml`, `Manifest.toml` | Julia 1.10.14 project: KomaMRIBase 0.15.2 and KomaMRIFiles 0.12.0. |

## Phantoms

Every phantom lives in one folder.

- In this repository, that folder is `../phantoms`.
- On the hackathon material, with this directory at `material/handson/day2/simulation/phantom-utils`, it is `material/data/phantoms`.

`ivs.phantom` and `outer.phantom` are the inputs. The notebook writes:

- `full-placenta.phantom`, with the flow, the breathing and the kicks kept as separate motions.
- `full-placenta-compiled.phantom`, the file the simulation runs. The flow is unchanged, so its cycle map still names the flow particles. Breathing and kicks are one extra path.

## Run

Open `gen-full-placenta.ipynb` with the Julia 1.10 kernel and run it from the top. The working directory can be this folder or the repository root. The setup cell includes `setup.jl`, which activates this project, loads the helper scripts, and resolves `DIR`.

A later session that reads `full-placenta.phantom` has to include `GaussianKick.jl` first. Koma reads `full-placenta-compiled.phantom` on its own.

`ivs.phantom` and `outer.phantom` come from `../pipeline`.
