# Day 2 · Numerical phantoms and MRI simulation with KomaMRI

Open **day2_dwi_epi_simulation.ipynb** for the Julia notebook. It builds the 2D placenta phantom, previews it in an interactive **KomaUI** window, and is the starting point for the day's simulation exercises.

## Run in the hackathon image

1. The environment downloads this folder to `~/material/handson/day2/simulation`, and copies it to your team's `day2/simulation` once your team is set up.
2. In JupyterLab, open the `simulation` folder and the notebook inside it. Keep the notebook beside `setup.jl`.
3. Select the **Julia 1.10** kernel, then run the **Setup** cell (`include("setup.jl")`). The first run downloads `phantom-utils` and the four placenta phantoms from [Zenodo](https://zenodo.org/records/24591782) into `~/material/data/phantoms/` (~1.1 GB) if they are not already present, loads the motion helpers, and opens KomaUI in the browser.

The exercises use the downloaded phantoms and run in the container Julia environment (`/opt/julia/env`), which needs KomaMRI and MAT. Open the KomaUI link printed by the Setup cell (port `9384` by default) to inspect phantoms, sequences and images interactively. The notebook variable `w` stays connected to that window: assigning `w.obj[]`, `w.seq[]`, `w.sys[]`, `w.raw[]` or `w.img[]` updates the GUI in real time.

## What to look for

- **Base tissues.** `ivs.phantom` carries periodic maternal blood flow in the intervillous space; `outer.phantom` is the static surrounding tissue. Adding them leaves the flow on the IVS spins only.
- **Configurable motions.** Optional B0 off-resonance on the outer tissue; rigid breathing along \(-y\); non-rigid fetal kicks (`GaussianKick`). Tweak amplitudes, rates and kick centres in the notebook, then rebuild.
- **Two assembled phantoms.** `placenta` / `full-placenta.phantom` keeps flow, breathing and kicks as separate motions and can be simulated directly (include `GaussianKick.jl` before reading it back). `sim` / `full-placenta-compiled.phantom` bakes those motions into a compiled displacement path, so motion evaluation is cheaper and simulations run faster.
- **Live preview.** After compiling, `w.obj[] = sim` (or `placenta`) pushes the in-memory phantom into KomaUI without rewriting disk files. Use `write_phantom` only when you want to overwrite the downloaded `.phantom` files.
- **Optional DVFs.** Ground-truth forward/backward deformation vector fields for breathing and kicks (without IVS flow) can be written to `~/material/data/dvf.mat` for a later motion-correction session.

## Files

| Location | Contents |
| --- | --- |
| `day2_dwi_epi_simulation.ipynb` | Main hackathon notebook: setup, placenta build/configure, KomaUI preview, optional DVF export, and simulation tasks (raw exports for reconstruction). |
| `solution.ipynb` | Organisers’ check notebook for Task 4 (hardware-delay N/2 ghosts: simulate with `seq2`, attach ideal `seq1` trajectory, export `.mrd`). |
| `setup.jl` | Activates the Julia environment, downloads Zenodo assets, loads helpers, and launches KomaUI (`w`). |
| `phantom-utils/` | Downloaded from Zenodo: `GaussianKick.jl`, `compile_motion.jl`, `dvf.jl`, and the offline notebook `gen-full-placenta.ipynb` (same build logic, kept for reproducibility outside the hackathon). |
| [`~/material/data/phantoms/`](../../../data/phantoms) | Intentionally empty in git. Filled by `setup.jl` with `ivs.phantom`, `outer.phantom`, `full-placenta.phantom` and `full-placenta-compiled.phantom`. See [`material/data/README.md`](../../../data/README.md). |

The large `.phantom` files stay on Zenodo so they are not committed to git. Re-run Setup after a clean environment if `material/data/phantoms/` is empty. To regenerate the assembled phantoms offline with only KomaMRIBase/KomaMRIFiles/MAT, use `phantom-utils/gen-full-placenta.ipynb` and its own `setup.jl`.
