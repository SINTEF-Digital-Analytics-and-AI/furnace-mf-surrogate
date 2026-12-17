#!/usr/bin/env bash
# reproduce.sh -- every computation behind the paper's results, in dependency order.
#
#   bash experiments/reproduce.sh cpu        # linear-lift studies and data diagnostics (CPU, about an hour)
#   bash experiments/reproduce.sh gpu        # network trainings (GPU; days in total, see below)
#   bash experiments/reproduce.sh analysis   # numbers and figures from results/ (CPU, minutes)
#
# Run from anywhere; all paths are relative to the repository root. The cpu and gpu steps need the COMSOL data in
# data/ (or set FURNACE_DATA). The analysis step gives every number from the files in results/ alone; without the
# data it skips the three figures that show the data itself. cpu and gpu overwrite files in results/.
#
# Provenance of the commands:
#   train_mf_compare.py  rebuilt from the saved config.json of every run (results/*/run_*/config.json) and
#                        checked to parse back to exactly the saved arguments. The runs of 2026-10-08 predate
#                        some options (window weighting, lin-lift settings, restart evaluation); their defaults
#                        do not change these runs' training.
#   run_pod_sweep.py     from the run logs, lift_config.json and the members/subsets recorded in by_run*.csv.
#   lin_lift_*.py        script defaults unless stated.
# Original runs: torch 2.6.0 + CUDA 12.4 (networks), numpy/scipy/scikit-learn on CPU (linear lift). Network
# results depend on hardware and library versions at the level of run-to-run noise; the lift is deterministic
# up to floating point.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
DEVICE=${DEVICE:-cuda}
FOLDS="0 1 2 3 4"
mkdir -p logs

cpu() {
    # Linear lift alone: training-size study (needed by run_pod_sweep --lift-from below), lag sets, error fields
    $PY experiments/lin_lift_ntrain_check.py --fresh               # -> results/lin_lift_ntrain
    $PY experiments/lin_lift_lag_check.py --fresh                  # -> results/lin_lift_lags
    $PY experiments/lin_lift_error_locations.py --compute --hf-modes 48   # -> results/lin_lift_errors_lag16h
    # Table 3 (ablation, ridge sensitivity), leave-one-run-out selection, extrapolation
    $PY experiments/lin_lift_open_items.py cache
    for cmd in ablation nested extrap; do $PY experiments/lin_lift_open_items.py $cmd --fresh; done
    $PY experiments/lin_lift_open_items.py summary                 # -> results/lin_lift_open_items/*/summary.csv
    # Fig. 3: 2D-vs-3D bias by region, mean over the 35 runs
    $PY experiments/region_bias_all_runs.py                        # -> results/region_bias_mean35.json
    # Table 7, surrogate timings (run on the machine you want to time)
    $PY experiments/timing_benchmark.py                            # -> results/timing_bench
}

gpu() {
    # --- Tables 1-2, Fig. 4: MF-POD vs progressive network, 16 modes, 5-fold CV (results/mf_compare) ---
    local COMMON="--split-mode cv --noisy-pyro --epochs 8000 --patience 300 --min-epochs 500 --batch-size 37 --amsgrad --device $DEVICE"
    local PROG="--methods progressive --latent-dim 8"
    local BASE="--methods baseline --baseline-dropout 0.0"
    declare -A CFG=(
        [prog_2d_first]="$PROG --target hf_minus_lf --levels lf_on_hf_pod:lstm,net_energy:dense,pyro:lstm"
        [prog_avail]="$PROG --levels net_energy:dense,pyro:lstm,lf_on_hf_pod:lstm"
        [base_2d]="$BASE --target hf_minus_lf --baseline-inputs lf_on_hf_pod"
        [base_2d_net]="$BASE --target hf_minus_lf --baseline-inputs net_energy,lf_on_hf_pod"
        [base_2d_all]="$BASE --target hf_minus_lf --baseline-inputs net_energy,lf_on_hf_pod,pyro"
        [base_net]="$BASE --baseline-inputs net_energy"
        [base_net_pyro]="$BASE --baseline-inputs net_energy,pyro"
        # energy-signal study (Table 2): cumulative input energy or instantaneous power instead of net energy
        [base_2d_inp]="$BASE --target hf_minus_lf --baseline-inputs input_energy,lf_on_hf_pod"
        [base_2d_pow]="$BASE --target hf_minus_lf --baseline-inputs power,lf_on_hf_pod"
        [base_inp]="$BASE --baseline-inputs input_energy"
        [base_inp_pyro]="$BASE --baseline-inputs input_energy,pyro"
        [base_pow]="$BASE --baseline-inputs power"
        [base_pow_pyro]="$BASE --baseline-inputs power,pyro"
    )
    for tag in "${!CFG[@]}"; do
        for f in $FOLDS; do
            $PY experiments/train_mf_compare.py $COMMON --tag $tag --cv-fold $f ${CFG[$tag]} \
                --out results/mf_compare > logs/mf_compare_${tag}_f$f.txt 2>&1
        done
    done
    $PY analysis/aggregate_cv.py --out results/mf_compare      # also caches the per-run RMSE

    # --- 48 modes, L2 0, 16 h lift (lags 0-32, 64 2D modes, ridge 1e-10): Fig. 5, Table 4 ---
    local LIFT="--lin-lift-lags 0 1 2 4 8 16 32 --lin-lift-2d-modes 64 --lin-lift-ridge 1e-10"
    local TRAIN="--members 5 --l2 0 --epochs 15000 --patience 300 --device $DEVICE"
    for f in $FOLDS; do
        # A (MF-POD on the rotated 2D field) and B (MF-POD on the lift) at 48 modes; A at 16 and 32 modes
        $PY experiments/run_pod_sweep.py --folds $f --modes 48 --methods A B $TRAIN $LIFT --out results/pod_sweep_cv_l20
        $PY experiments/run_pod_sweep.py --folds $f --modes 32 16 --methods A $TRAIN $LIFT --out results/pod_sweep_cv_l20
        # B at 16 and 32 modes
        $PY experiments/run_pod_sweep.py --folds $f --modes 16 32 --methods B $TRAIN $LIFT --out results/pod_sweep_cv_l20_B
        # A with an L2 penalty of 1e-6 (Section 4.2; the settings of the original sweep)
        $PY experiments/run_pod_sweep.py --folds $f --modes 16 32 48 --methods A --members 10 --l2 1e-6 --epochs 2000 \
            --patience 100 --device $DEVICE --out results/pod_sweep_l2_1e-6
        # Table 4: MF-POD given the lift's inputs (C), 33-step windows
        $PY experiments/run_pod_sweep.py --folds $f --modes 48 --methods C --seq-length 33 $TRAIN $LIFT \
            --out results/exp2_mfpod_2dbasis
        # Table 4: progressive network given the lift's inputs
        $PY experiments/train_mf_compare.py --split-mode cv --cv-fold $f --n-pod-3d 48 --seq-length 33 \
            --target hf_minus_lf $LIFT --members 5 --epochs 15000 --patience 300 --l2 0.0 --batch-size 37 \
            --amsgrad --device $DEVICE --time-shift-eval --restart-eval --methods progressive \
            --levels lf_on_hf_pod:lstm,lf2d_lift:lstm,net_energy:dense --latent-dim 8 \
            --out results/exp2_progressive_2dbasis > logs/exp2_progressive_f$f.txt 2>&1
        # Table 5, Fig. 5 right: 5 and 10 training runs (3 random subsets per fold), lift chosen on validation
        for n in 5 10; do
            $PY experiments/run_pod_sweep.py --folds $f --modes 48 --n-train $n --subsets 0 1 2 --methods A \
                $TRAIN --lift-from results/lin_lift_ntrain/results.csv --out results/pod_sweep_ntrain_l20
            $PY experiments/run_pod_sweep.py --folds $f --modes 48 --n-train $n --subsets 0 1 2 --methods B \
                $TRAIN --lift-from results/lin_lift_ntrain/results.csv --out results/pod_sweep_ntrain_l20_B
        done
    done
    for d in pod_sweep_cv_l20 pod_sweep_cv_l20_B pod_sweep_l2_1e-6 exp2_mfpod_2dbasis pod_sweep_ntrain_l20 pod_sweep_ntrain_l20_B; do
        $PY experiments/run_pod_sweep.py --summary-only --out results/$d
    done
    # Table 6: extrapolation, 15 regular runs + pw17 -> irregular runs
    $PY experiments/run_pod_sweep.py --split-mode plus_one --plus-one-run pw17 --modes 16 32 48 --methods A B \
        $TRAIN $LIFT --out results/pod_sweep_extrap_l20
    $PY experiments/run_pod_sweep.py --summary-only --out results/pod_sweep_extrap_l20
    # Section 5.2: error by POD mode band (reloads the pod_sweep_cv_l20 checkpoints; same machine)
    $PY experiments/mode_errors_l20.py                             # -> results/mode_errors_l20_by_fold.csv
}

analysis() {
    $PY analysis/make_numbers.py               # -> results/numbers.tex, results/paper_numbers.json
    $PY analysis/make_paper_figures.py geometry_2d geometry_3d power_plans region_bias cv_results linear_lift regions
}

case "${1:-}" in
    cpu) cpu ;;
    gpu) gpu ;;
    analysis) analysis ;;
    *) echo "usage: bash experiments/reproduce.sh cpu|gpu|analysis"; exit 1 ;;
esac
