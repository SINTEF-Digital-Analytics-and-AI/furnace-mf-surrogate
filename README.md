# Surrogate models for a graphite production furnace

Code and result files for the paper

> S. T. Galtung, G. Robbiani, S. Eidnes, U. Thisted, M. Sparta. *Surrogate models for a graphite production
> furnace.* (2026, in preparation)

The paper recovers the 3D temperature field of a toy graphitisation furnace from a fast 2D axisymmetric
simulation and a few 3D training runs. It compares two multi-fidelity surrogates based on POD and LSTM networks
(MF-POD and a progressive network) with a lagged linear least-squares map from the 2D field to the 3D POD
coefficients (the *linear lift*).

## Contents

| Folder | What it holds |
|---|---|
| `mf_torch/` | Shared data pipeline (loading, region filter, POD, 2D-to-3D mapping, linear lift), the networks (MF-POD LSTM, progressive network) and the training loop |
| `experiments/` | The scripts that produced the results, and `reproduce.sh` with every command in order |
| `analysis/` | Every number and figure in the paper, computed from `results/` |
| `results/` | The result files the paper's numbers and figures are computed from (summaries, per-run errors and run configurations; no model checkpoints) |
| `tests/` | Unit tests of `mf_torch` |
| `data/` | The COMSOL simulation data (not in the repository, see below) |

## Installation

```bash
conda env create -f environment.yml
conda activate furnace-mf
```

or `pip install -r requirements.txt` with Python 3.11. A GPU is only needed to retrain the networks.
The figures use Latin Modern Roman from a TeX installation (found with `kpsewhich`) and fall back to
Computer Modern without one.

## Data

The 35 simulated heating schedules (2D and 3D nodal temperatures every 0.5 h over 30 h, plus input and cooling
energies and a pyrometer reading) are archived at **[Zenodo DOI to be added]**. Unpack them into `data/`, or set
`FURNACE_DATA` to their folder. Per run `PW<i>` there are three files: `PW<i>_T2D.csv`, `PW<i>_T3D.csv` and
`PW<i>_Results.csv`. Runs 1-15 are the regular schedules, 16-35 the irregular ones.

The same archive holds `results_large.zip`: the evaluated test fields of one CV experiment (`results.pkl`,
used for two node counts and the reference error levels) and the linear lift's pointwise error fields
(`err_hf48_fold*.npz`, Section 6). Unpack it into `results/`. Without it, `analysis/make_numbers.py` takes the
few numbers that need these files from `results/large_inputs_cache.json` and says so.

## Reproducing the paper

```bash
bash experiments/reproduce.sh analysis   # every number (results/numbers.tex) and figure (figures/) from results/; minutes
bash experiments/reproduce.sh cpu        # recompute the linear-lift studies and data diagnostics; about an hour on a laptop
bash experiments/reproduce.sh gpu        # retrain all networks; several GPU days in total
```

The `analysis` step reproduces all numbers in the paper from the files in `results/`. The `cpu` step reproduces
the linear-lift results exactly (up to floating point). The networks are reproducible in distribution, not
bit for bit: retraining on other hardware or library versions gives run-to-run differences of the size of the
ensemble spread reported in the paper. Network results were produced with PyTorch 2.6.0 and CUDA 12.4.

`analysis/make_numbers.py` writes every number the paper quotes to `results/paper_numbers.json`, each with
the file it was computed from, and to `results/numbers.tex` as LaTeX macros (`\res{key}`).

Figure and table numbers refer to the submitted version of the paper.

| Paper | Script | Results |
|---|---|---|
| Fig. 3 (2D-vs-3D bias by region) | `experiments/region_bias_all_runs.py` | `results/region_bias_mean35.json` |
| Tables 1-2, Fig. 4 (MF-POD vs progressive, 16 modes; energy signals) | `experiments/train_mf_compare.py` | `results/mf_compare` |
| Table 3 (lift inputs x history x modes), ridge sensitivity | `experiments/lin_lift_open_items.py ablation` | `results/lin_lift_open_items/ablation*` |
| Lag sets of the lift | `experiments/lin_lift_lag_check.py` | `results/lin_lift_lags` |
| Fig. 5a (MF-POD vs lift at 16/32/48 modes) | `experiments/run_pod_sweep.py` | `results/pod_sweep_cv_l20`, `results/pod_sweep_cv_l20_B` |
| Table 4 (networks given the lift's inputs) | `run_pod_sweep.py`, `train_mf_compare.py` | `results/exp2_mfpod_2dbasis`, `results/exp2_progressive_2dbasis` |
| Table 5, Fig. 5b (training-set size) | `lin_lift_ntrain_check.py`, `run_pod_sweep.py --n-train` | `results/lin_lift_ntrain`, `results/pod_sweep_ntrain_l20*` |
| Lift size chosen without validation runs | `lin_lift_open_items.py nested` | `results/lin_lift_open_items/nested` |
| Table 6 (extrapolation regular -> irregular) | `lin_lift_open_items.py extrap`, `run_pod_sweep.py --split-mode plus_one` | `results/lin_lift_open_items/extrap`, `results/pod_sweep_extrap_l20` |
| Section 6 (where the lift's errors are; error by POD mode band) | `lin_lift_error_locations.py`, `mode_errors_l20.py` | `results/lin_lift_errors_lag16h`, `results/mode_errors_l20_by_fold.csv` |
| Table 7 (computational cost) | `experiments/timing_benchmark.py` | `results/timing_bench` |

All runs use the same 5-fold cross-validation over the 35 runs (22 training, 6 validation and 7 test runs
per fold, stratified by regular and irregular schedules).

## Licence

[To be decided before publication.]

## Acknowledgements

This research is funded by the Research Council of Norway through the Green Platform project *GreenBox*
(project number 346625). The MF-POD network (`mf_torch/mfnn.py`) is the original code by Paolo Conti.
