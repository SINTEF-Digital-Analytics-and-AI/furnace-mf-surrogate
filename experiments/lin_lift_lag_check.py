#!/usr/bin/env python
"""
lin_lift_lag_check.py -- which time lags should the linear lift use?

The improved linear lift (run_pod_sweep.py --lin-lift-2d-modes 64) regresses the HF POD
coefficients on lf_on_hf_pod + the first 64 modes of the 2D field on its own basis, each at a fixed set of lags
(default 0, 1, 2, 4, 8 steps; 1 step = 0.5 h). This script compares lag sets on the linear lift ALONE (no network):
per fold and HF mode count the dataset is built once, and each lag set is fitted on the training runs with its
ridge penalty chosen on the validation runs. The lag set should be chosen on the VALIDATION error (val_mae);
the test error is reported alongside.

  python lin_lift_lag_check.py                    # all folds (a few minutes on a CPU)
  python lin_lift_lag_check.py --folds 0 1        # partial; rows are appended to <out>/by_run.csv
  python lin_lift_lag_check.py --summary-only
  python lin_lift_lag_check.py --features hf --out results/lin_lift_lags_hf   # HF basis only, no 2D basis

Outputs under --out (default results/lin_lift_lags): by_run.csv (test runs), val.csv (validation MAE per fold),
summary.csv.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path[:0] = [_ROOT, _HERE]
os.chdir(_ROOT)   # relative paths (data/, results/, --out) are from the repository root
from mf_torch.data import DataConfig, build_dataset, fit_linear_lift, apply_linear_lift  # noqa: E402

LAG_SETS = {
    '0': (0,),
    '0-1': (0, 1),
    '0-2': (0, 1, 2),
    '0,1,2,4 (2 h)': (0, 1, 2, 4),
    '0,1,2,4,8 (current, 4 h)': (0, 1, 2, 4, 8),
    '0-8 all (4 h)': tuple(range(9)),
    '0,2,4,6,8 (4 h)': (0, 2, 4, 6, 8),
    '0,4,8 (4 h)': (0, 4, 8),
    '0,1,2,4,8,16 (8 h)': (0, 1, 2, 4, 8, 16),
    '0,1,2,4,8,16,32 (16 h)': (0, 1, 2, 4, 8, 16, 32),
    '0,4,8,16,32 (16 h)': (0, 4, 8, 16, 32),
    '0,1,2,4,8,16,32,48 (24 h)': (0, 1, 2, 4, 8, 16, 32, 48),
    '0,4,8,16,32,48 (24 h)': (0, 4, 8, 16, 32, 48),
    '0,4,8,16,24,32,40,48 (24 h)': (0, 4, 8, 16, 24, 32, 40, 48),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--hf-modes', type=int, nargs='+', default=[16, 32, 48])
    p.add_argument('--modes-2d', type=int, default=64)
    p.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--cv-folds', type=int, default=5)
    p.add_argument('--ridges', type=float, nargs='+', default=[1e-10, 1e-8, 1e-6, 1e-4])
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--features', choices=['hf+2d', 'hf'], default='hf+2d',
                   help="regressors: lf_on_hf_pod + 2D-basis modes ('hf+2d', default) or lf_on_hf_pod only ('hf')")
    p.add_argument('--out', default='results/lin_lift_lags')
    p.add_argument('--fresh', action='store_true', help='delete the rows already in <out> first')
    p.add_argument('--summary-only', action='store_true')
    return p.parse_args()


def run_mae(ds, coeffs, split):
    err = np.abs(ds.reconstruct(coeffs) - ds.T_3d[split])          # (nodes, T, runs)
    return err.mean(axis=(0, 1)), err


def summarize(out):
    df = pd.read_csv(os.path.join(out, 'by_run.csv'))
    val = pd.read_csv(os.path.join(out, 'val.csv'))
    order = list(LAG_SETS)
    t = df.groupby(['hf_modes', 'lags']).agg(folds=('fold', 'nunique'), runs=('run', 'count'), test_mae=('mae', 'mean'),
                                             test_p99=('p99', 'mean'))
    v = val.groupby(['hf_modes', 'lags']).agg(val_mae=('val_mae', 'mean'), ridge_median=('ridge', 'median'))
    s = t.join(v).reset_index()
    s['lags'] = pd.Categorical(s['lags'], order, ordered=True)
    s = s.sort_values(['hf_modes', 'lags']).set_index(['hf_modes', 'lags'])
    s.to_csv(os.path.join(out, 'summary.csv'))
    pd.set_option('display.width', 200)
    print('\nLinear lift alone, MAE in °C; choose on val_mae:')
    print(s.round(4).to_string())
    return s


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.summary_only:
        summarize(a.out); return
    if a.fresh:
        for f in ('by_run.csv', 'val.csv', 'features.txt'):
            if os.path.exists(os.path.join(a.out, f)):
                os.remove(os.path.join(a.out, f))
    # rows are appended, so one --out must hold one feature set (the rows do not record it)
    tag = os.path.join(a.out, 'features.txt')
    if os.path.exists(tag):
        with open(tag) as fh:
            old = fh.read().strip()
        if old != a.features:
            sys.exit(f'{a.out} holds --features {old} rows, now {a.features}: use another --out')
    elif os.path.exists(os.path.join(a.out, 'by_run.csv')):
        print(f'[warn] {a.out}/by_run.csv has no features.txt; assuming it holds --features {a.features} rows')
    with open(tag, 'w') as fh:
        fh.write(a.features + '\n')
    for fold in a.folds:
        for hf in a.hf_modes:
            t0 = time.time()
            ds = build_dataset(DataConfig(split_mode='cv', cv_folds=a.cv_folds, cv_fold=fold, n_pod_3d=hf,
                                          n_pod_2d=a.modes_2d, n_pod_large=max(64, hf, a.modes_2d), seed=a.seed),
                               verbose=False)
            if a.features == 'hf':
                X = {s: ds.raw[s]['lf_on_hf_pod'] for s in ('train', 'val', 'test')}
            else:
                X = {s: np.concatenate([ds.raw[s]['lf_on_hf_pod'], ds.raw[s]['lf2d_pod']], axis=-1)
                     for s in ('train', 'val', 'test')}
            rows, vrows = [], []
            for name, lags in LAG_SETS.items():
                best = None
                for lam in a.ridges:
                    lift = fit_linear_lift(X['train'], ds.raw['train']['hf_pod'], lags, lam)
                    v = run_mae(ds, apply_linear_lift(lift, X['val']), 'val')[0].mean()
                    if best is None or v < best[0]:
                        best = (v, lam, lift)
                v, lam, lift = best
                vrows.append(dict(hf_modes=hf, fold=fold, lags=name, ridge=lam, val_mae=v,
                                  n_features=X['train'].shape[-1] * len(lags) + 1))
                mae, err = run_mae(ds, apply_linear_lift(lift, X['test']), 'test')
                for i, r in enumerate(ds.runs['test']):
                    rows.append(dict(hf_modes=hf, fold=fold, lags=name, run=r, mae=mae[i],
                                     p99=np.percentile(err[:, :, i], 99)))
            for f, rs in (('by_run.csv', rows), ('val.csv', vrows)):
                p = os.path.join(a.out, f)
                pd.DataFrame(rs).to_csv(p, mode='a', header=not (os.path.exists(p) and os.path.getsize(p) > 0), index=False)
            print(f'[fold {fold}, {hf} HF modes] {time.time() - t0:.0f} s', flush=True)
    summarize(a.out)


if __name__ == '__main__':
    main()
