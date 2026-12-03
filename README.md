# HALOPROBE — reference implementation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24420332.svg)](https://doi.org/10.5281/zenodo.24420332)

Halo-probing transition operator for adaptive particle discretizations.
Companion code to the manuscript submitted to *Computer Physics Communications*
(article type: Computer Programs in Physics).

The operator forms a single transition that can be switched off: massless probe points
measure a local length scale, a legality gate decides where a transition is allowed,
the missing kernel fraction is compensated (analytic for a planar seam, dense stencil for a
curved one), child particles are spawned by density, and the transfer is conservative.

## Requirements

* Python 3.9 or newer
* NumPy (`pip install -r requirements.txt`)
* No other dependency; single-threaded; about 50 MB for the 1-D suite and 1 GB for the 3-D cases.
* Plotting is optional: the figure scripts need `pip install matplotlib`, nothing else does.

### Tested environments

* macOS arm64, Python 3.12.14, NumPy 2.3.5 (2026-12-03, no virtualenv)
* Python 3.9.6, NumPy 1.x (development)

## Install

```bash
python3 -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
python3 -m pip install -r requirements.txt
```

## Run the checks

From this directory:

```bash
python3 check_all.py                      # 13 operator checks, < 1 s, exit code 0 on success
python3 paper-repro/verify.py             # the numbers of the paper, ~5 min, prints PASS/FAIL
python3 paper-repro/check_paper.py        # 38-item cross-check against expected/, ~1 s
```

`check_paper.py` compares the archived outputs in `expected/` with the values quoted in the
manuscript; every line prints the paper value, the archived value and the tolerance. A passing
run ends with `38 of 38` and exit code 0.

Optional diagnostics (parameter sweeps of the ghost-fluid-style baseline, sub-cell sampling):

```bash
python3 paper-repro/gf_sweep.py            # plane seam, two baseline parameters
python3 paper-repro/gf_sweep_curved.py     # step and curved seams
python3 paper-repro/subcell_sweep.py       # sub-cell wet fraction, three amplitudes
python3 paper-repro/cellfrac_sweep.py      # geometric volume fraction (negative result)
```

## Layout

| Path | Content |
|---|---|
| `halo_core.py` | probe operator, legality gate, compensation, spawning, conservative transfer |
| `halo_algo_min.py` | the transition band as a single-file one-dimensional demonstration |
| `check_all.py` | the 13-check verification suite |
| `seam3d_side.py` | the three-dimensional dynamic hybrid (particle region / level region) |
| `paper-repro/` | recomputation scripts for the numbers of the paper (`verify.py`, `verify_ext.py`) and the cross-check (`check_paper.py`) |
| `expected/` | archived outputs used by `check_paper.py` |
| `seam3d_side_gfsweep.py` | the solver with the two baseline parameters exposed (`GF_MODE`, `GF_MASS_K`) |
| `seam3d_side_subcell_experiment.py` | sub-cell wet-fraction variant (`subcell="ramp"`) |
| `seam3d_side_cellfrac_experiment.py` | geometric cell-volume-fraction variant (`subcell="cellfrac"`) |

## Scope

The host solvers shipped here are written for validation, not production flow solvers.
Far-field boundaries are wall images with hydrostatic pressure extrapolation.
Free surfaces are outside the operator's scope.

## Citation

* Concept DOI (all versions): https://doi.org/10.5281/zenodo.24420332
* Code archive: https://doi.org/10.5281/zenodo.24587923
* Repository: https://github.com/crystchrisxx-design/halo-probing
* This release (v8.1-cpc): https://doi.org/10.5281/zenodo.24783904
* Previous release (v8-cpc): https://doi.org/10.5281/zenodo.24781515

## Licence

MIT. See `LICENSE`.
