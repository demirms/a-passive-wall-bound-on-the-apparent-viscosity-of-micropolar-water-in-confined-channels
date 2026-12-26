# A passive-wall bound on the apparent viscosity of micropolar water in confined channels

Code and data behind the paper *A passive-wall bound on the apparent viscosity of micropolar water in confined channels* by Mehmet Şirin Demir (Istanbul University-Cerrahpaşa, Faculty of Engineering, Department of Mechanical Engineering, Istanbul, Türkiye), submitted to *Physics of Fluids*.

## Contents

| Folder | What it holds |
|---|---|
| `kod/` | Python scripts that compute every number, table and figure of the paper, the solver modules they share, the parameter files (`kod/params/`), the saved screen output of each script (`*_output.txt`) and the distributed data table (`kod/data/water_viscosity_data_public.csv`, 142 rows, with `kod/data/README_data.md`). `kod/README.md` lists which script produces which figure, table and number, with parameters, meshes and tolerances. |

## Use of artificial intelligence

All Python scripts in this repository were written with an artificial-intelligence tool: Claude Opus 5.5 (Anthropic) for the original work and Claude Opus 5.6 (Anthropic) for the scripts added in the revised version. `kod/README.md` lists the computational checks of the key results with the script and the outcome of each check.

## Reproducing the results

```
cd kod
python run_all.py
```

`run_all.py` runs the scripts listed in `kod/run_all.txt` in order. Python 3.12 with NumPy, SciPy, SymPy (with mpmath) and Matplotlib is required; the four scripts that read source PDFs also import PyMuPDF and Pillow at start-up, so these two packages must be installed even to reach the SKIPPED message. The exact versions are in `kod/README.md`. Set `OPENBLAS_NUM_THREADS=1`; the slowest script takes about 20 min. Three computations on 320 x 320 grids (`check_duct_converged_differences.py`, `square_ceiling_fd_check.py`, and the finite-difference check in `tube_joint_eta_r_zeta.py`) need about 4-5 GB of RAM; on smaller machines they stop with a MemoryError and keep their saved outputs. On Windows, clone into a short path (e.g. `C:\src\`) or enable long paths. Figures are written to `sekil/` and the working data table to `01_arastirma/` next to `kod/` (both created if missing).

Four scripts read figures or tables from copyrighted source papers, which are not distributed. Without those files they print `SKIPPED: source PDF required, not distributed` and keep their saved outputs, which are included.

## Licence and citation

The code is released under the MIT License (see `LICENSE`). Please cite the paper when using the code or the data. The data table was compiled from the published measurements cited in the paper; the original sources should be cited for the measurements themselves.
