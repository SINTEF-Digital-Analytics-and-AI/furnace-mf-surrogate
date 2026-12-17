# Surrogate models for a graphite production furnace

Code and result files for the paper

> S. T. Galtung, G. Robbiani, S. Eidnes, U. Thisted, M. Sparta. *Surrogate models for a graphite production
> furnace.* (2026, in preparation)

The paper recovers the 3D temperature field of a proof-of-concept graphitisation furnace from a fast 2D axisymmetric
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

or `pip install -r requirements.txt` with Python 3.11 (the environment file installs the same list). A GPU is only needed to retrain the networks.
The figures use Latin Modern Roman from a TeX installation (found with `kpsewhich`) and fall back to
Computer Modern without one.

## Data

The 35 simulated heating schedules (2D and 3D nodal temperatures every 0.5 h over 30 h, plus input and cooling
energies and a pyrometer reading) are not part of this repository. They are archived at **[DOI]** as
`furnace_comsol_data.zip` (about 920 MB unzipped). Unzip it into `data/`, or set `FURNACE_DATA` to the folder that holds the
files. Per run `PW<i>` there are three files: `PW<i>_T2D.csv`, `PW<i>_T3D.csv` and
`PW<i>_Results.csv`. Runs 1-15 are the regular schedules, 16-35 the irregular ones. The files are COMSOL text
exports: header lines start with `%`, followed by comma-separated values.

| File | Contents |
|---|---|
| `PW<i>_T3D.csv` | 3D model: X, Y, Z (m) of each node, then its temperature (°C) at t = 0, 0.5, ..., 30 h (61 columns) |
| `PW<i>_T2D.csv` | 2D axisymmetric model: R, Z (m) of each node, then the same 61 temperature columns |
| `PW<i>_Results.csv` | Time series for both models: power, input and cooling energy, pyrometer and probe temperatures |

The noisy pyrometer reading used in the paper is not in the data: it is simulated from the exact reading by
`simulate_unreliable_pyrometer` in `mf_torch/comsol_io.py`.

Two large intermediate results are not in the repository either: the evaluated test fields of one CV experiment
(`results/mf_compare/*_base_2d_all_*/results.pkl`, used for two node counts and the reference error levels; written
by the `gpu` step) and the linear lift's pointwise error fields (`results/lin_lift_errors_lag16h/err_hf48_fold*.npz`,
Section 4.2; written by the `cpu` step). They are archived with the data at **[DOI]** as
`furnace_large_results.zip` (about 230 MB); unzip it into the repository root, which puts the files in place.

What works without the data:

| Step | Without the COMSOL data |
|---|---|
| `analysis`, numbers | All of them. The few that are computed from the data or the large files are read from `results/large_inputs_cache.json`, with a note |
| `analysis`, figures | `region_bias`, `cv_results`, `linear_lift` and `regions`. `geometry_2d`, `geometry_3d` and `power_plans` are skipped, with a note |
| `cpu`, `gpu` | Nothing: both need the data |

## Reproducing the paper

```bash
bash experiments/reproduce.sh analysis   # numbers (results/numbers.tex) and figures (figures/) from results/; minutes
bash experiments/reproduce.sh cpu        # recompute the linear-lift studies and data diagnostics; about an hour on a laptop
bash experiments/reproduce.sh gpu        # retrain all networks; several GPU days in total
```

The `analysis` step reproduces all numbers in the paper from the files in `results/`. The `cpu` step recomputes
the linear-lift results from the data; every number quoted in the paper comes out the same. Single rows of
`results/lin_lift_ntrain` can differ by up to a few hundredths of a degree between machines, where a lift with many
regressors is fitted to very few runs. The networks are reproducible in distribution, not
bit for bit: retraining on other hardware or library versions gives run-to-run differences of the size of the
ensemble spread reported in the paper. Network results were produced with PyTorch 2.6.0 and CUDA 12.4.
The timings of Table 7 were measured separately, with PyTorch 2.15.0 and numpy 2.5.3 on the CPU named in
`results/timing_bench/summary.csv`; they depend on the machine.

The `cpu` and `gpu` steps overwrite or add to the files in `results/`. `git diff` then shows what changed, and
`git checkout results` restores the published files (new `run_*` folders must be deleted by hand: where a fold has
several runs, the analysis uses the newest).

`analysis/make_numbers.py` writes every number the paper quotes to `results/paper_numbers.json`, each with
the file it was computed from, and to `results/numbers.tex` as LaTeX macros (`\res{key}`).

Figure, table and section numbers refer to the version submitted to *Data-Centric Engineering*.

| Paper | Script | Results |
|---|---|---|
| Figs. 1-2 and the appendix figure (fields, power schedules, furnace regions) | `analysis/make_paper_figures.py` | drawn from the COMSOL data; `regions` needs no input |
| Fig. 3 (2D-vs-3D bias by region) | `experiments/region_bias_all_runs.py` | `results/region_bias_mean35.json` |
| Tables 1-2, Fig. 4 (MF-POD vs progressive, 16 modes; energy signals) | `experiments/train_mf_compare.py` | `results/mf_compare` |
| Table 3 (lift inputs x history x modes), ridge sensitivity | `experiments/lin_lift_open_items.py ablation` | `results/lin_lift_open_items/ablation*` |
| Lag sets of the lift | `experiments/lin_lift_lag_check.py` | `results/lin_lift_lags` |
| Fig. 5 left (MF-POD vs lift at 16/32/48 modes) | `experiments/run_pod_sweep.py` | `results/pod_sweep_cv_l20`, `results/pod_sweep_cv_l20_B` |
| MF-POD with an L2 penalty of 1e-6 at 16/32/48 modes (Section 4.2) | `run_pod_sweep.py --l2 1e-6` | `results/pod_sweep_l2_1e-6` (10 members, up to 2000 epochs) |
| Table 4 (networks given the lift's inputs; trained on 33-step windows, all others on 10-step windows) | `run_pod_sweep.py`, `train_mf_compare.py` | `results/exp2_mfpod_2dbasis`, `results/exp2_progressive_2dbasis` |
| Table 5, Fig. 5 right (training-set size) | `lin_lift_ntrain_check.py`, `run_pod_sweep.py --n-train` | `results/lin_lift_ntrain`, `results/pod_sweep_ntrain_l20*` |
| Lift size chosen without validation runs | `lin_lift_open_items.py nested` | `results/lin_lift_open_items/nested` |
| Table 6 (extrapolation regular -> irregular) | `lin_lift_open_items.py extrap`, `run_pod_sweep.py --split-mode plus_one` | `results/lin_lift_open_items/extrap`, `results/pod_sweep_extrap_l20` |
| Section 4.2 (where the lift's errors are), Section 5.2 (error by POD mode band) | `lin_lift_error_locations.py`, `mode_errors_l20.py` | `results/lin_lift_errors_lag16h`, `results/mode_errors_l20_by_fold.csv` |
| Table 7 (computational cost) | `experiments/timing_benchmark.py` | `results/timing_bench` |

All runs use the same 5-fold cross-validation over the 35 runs (22 training, 6 validation and 7 test runs
per fold, stratified by regular and irregular schedules).

## Licence

The code is licensed under the MIT licence (see `LICENSE`), except `mf_torch/mfnn.py`, which is the original
MF-POD network by Paolo Conti ([ContiPaolo/MultiFidelity_POD](https://github.com/ContiPaolo/MultiFidelity_POD)),
included unchanged; its copyright remains with its author. The simulation data at **[DOI]** are licensed under
CC BY 4.0.

## Acknowledgements

This research is funded by the Research Council of Norway through the Green Platform project *GreenBox*
(project number 346625).

The MF-POD network (`mf_torch/mfnn.py`) is the original code by Paolo Conti.
