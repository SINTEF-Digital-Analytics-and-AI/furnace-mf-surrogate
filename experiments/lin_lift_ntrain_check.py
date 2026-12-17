#!/usr/bin/env python
"""
lin_lift_ntrain_check.py -- how many 3D training runs does the linear lift need?

Learning curve of the linear lift ALONE (no network). Same run-level 5-fold CV test and validation runs as
run_pod_sweep.py; the 22 training runs of each fold are subsampled to --sizes runs (random subsets, --repeats
per size; all 22 once). Everything learned from data is refitted on the subset only: the 3D and 2D POD bases
and the regression. Per (fold, size, subset) the dataset is built once with 48 3D modes; 16 / 32 / 48 modes are
its leading columns (the bases are truncations of one SVD, so this equals building them separately).

Lift configurations (regressors = lf_on_hf_pod + first k modes of the 2D field on its own basis, lagged):
  '16h, 2D k'   lags 0,1,2,4,8,16,32 (up to 16 h), k = 8 / 16 / 32 / 64   ('16h, 2D 64' = current best, 22 runs)
  '4h, 2D k'    lags 0,1,2,4,8 (up to 4 h),        k = 8 / 16 / 32 / 64
Each is fitted with every ridge penalty in --ridges; the penalty, and for the 'tuned' row also the
configuration, are chosen on the validation MAE. Reported: test MAE pooled over the fold's 7 test runs.

  python lin_lift_ntrain_check.py --folds 0           # appends to <out>/results.csv, skips finished subsets
  python lin_lift_ntrain_check.py --fresh             # recompute (the repository ships a finished results.csv)
  python lin_lift_ntrain_check.py --summary-only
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
from mf_torch.data import DataConfig, build_dataset, fit_linear_lift, apply_linear_lift, _split_runs  # noqa: E402

CONFIGS = {f'{h}, 2D {k}': (lags, k)
           for h, lags in (('16h', (0, 1, 2, 4, 8, 16, 32)), ('4h', (0, 1, 2, 4, 8)))
           for k in (8, 16, 32, 64)}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--hf-modes', type=int, nargs='+', default=[16, 32, 48])
    p.add_argument('--sizes', type=int, nargs='+', default=[3, 5, 10, 15, 22])
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--cv-folds', type=int, default=5)
    p.add_argument('--ridges', type=float, nargs='+', default=[1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1])
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--out', default='results/lin_lift_ntrain')
    p.add_argument('--fresh', action='store_true', help='delete <out>/results.csv first and recompute everything')
    p.add_argument('--summary-only', action='store_true')
    return p.parse_args()


def fold_runs(fold, a):
    cfg = DataConfig(split_mode='cv', cv_folds=a.cv_folds, cv_fold=fold, seed=a.seed)
    idx = _split_runs(cfg)
    return {s: [cfg.runs[i] for i in idx[s]] for s in idx}


def subsets(train, sizes, repeats, fold):
    out = []
    for n in sizes:
        if n >= len(train):
            out.append((len(train), 0, list(train)))
            continue
        for rep in range(repeats):
            rng = np.random.default_rng(1000 * fold + 10 * n + rep)
            out.append((n, rep, sorted(rng.choice(train, n, replace=False).tolist())))
    return out


def mae(POM, coeffs, T):
    """Mean |error| over nodes and times, pooled over runs (equal weight per run)."""
    return float(np.abs(np.einsum('ip,kjp->ijk', POM, coeffs) - T).mean())


def summarize(out):
    df = pd.read_csv(os.path.join(out, 'results.csv'))
    order = ['POD floor', 'tuned'] + list(CONFIGS)
    g = df.groupby(['hf_modes', 'n_train', 'config'])
    s = g.agg(subsets=('test_mae', 'count'), test_mae=('test_mae', 'mean'), test_sd=('test_mae', 'std'),
              ridge_median=('ridge', 'median')).reset_index()
    s['config'] = pd.Categorical(s['config'], order, ordered=True)
    s = s.sort_values(['hf_modes', 'config', 'n_train']).set_index(['hf_modes', 'config', 'n_train'])
    s.to_csv(os.path.join(out, 'summary.csv'))
    pd.set_option('display.width', 200)
    print('\nLinear lift alone vs number of 3D training runs: test MAE in °C (mean over folds and subsets; '
          'test_sd = spread between them)')
    print(s.round(4).to_string())
    t = df[df.config == 'tuned'].groupby(['hf_modes', 'n_train'])['chosen'].agg(lambda c: c.value_counts().to_dict())
    print('\nConfiguration chosen on validation (tuned):'); print(t.to_string())
    return s


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'results.csv')
    if a.summary_only:
        summarize(a.out); return
    if a.fresh and os.path.exists(path):
        os.remove(path)
    done = set()
    if os.path.exists(path) and os.path.getsize(path) > 0:
        d = pd.read_csv(path)
        done = set(zip(d.fold, d.n_train, d.rep))
    k2d_max = max(k for _, k in CONFIGS.values())
    for fold in a.folds:
        fr = fold_runs(fold, a)
        for n, rep, tr in subsets(fr['train'], a.sizes, a.repeats, fold):
            if (fold, n, rep) in done:
                continue
            t0 = time.time()
            ds = build_dataset(DataConfig(split_mode='explicit', train_runs=tr, val_runs=fr['val'], test_runs=fr['test'],
                                          n_pod_3d=max(a.hf_modes), n_pod_2d=k2d_max, n_pod_large=64, seed=a.seed),
                               verbose=False)
            raw = ds.raw
            rows = []
            for hf in a.hf_modes:
                POM = ds.POM_3d[:, :hf]
                Y = raw['train']['hf_pod'][..., :hf]
                rows.append(dict(config='POD floor', ridge=np.nan, val_mae=np.nan, chosen='',
                                 test_mae=mae(POM, raw['test']['hf_pod'][..., :hf], ds.T_3d['test'])))
                best_all = None
                for name, (lags, k) in CONFIGS.items():
                    X = {s: np.concatenate([raw[s]['lf_on_hf_pod'][..., :hf], raw[s]['lf2d_pod'][..., :k]], axis=-1)
                         for s in ('train', 'val', 'test')}
                    best = None
                    for lam in a.ridges:
                        lift = fit_linear_lift(X['train'], Y, lags, lam)
                        v = mae(POM, apply_linear_lift(lift, X['val']), ds.T_3d['val'])
                        if best is None or v < best[0]:
                            best = (v, lam, lift)
                    v, lam, lift = best
                    t = mae(POM, apply_linear_lift(lift, X['test']), ds.T_3d['test'])
                    rows.append(dict(config=name, ridge=lam, val_mae=v, chosen=name, test_mae=t))
                    if best_all is None or v < best_all['val_mae']:
                        best_all = dict(config='tuned', ridge=lam, val_mae=v, chosen=name, test_mae=t)
                rows.append(best_all)
                for r in rows[-(len(CONFIGS) + 2):]:
                    r.update(hf_modes=hf, fold=fold, n_train=n, rep=rep, train_runs=' '.join(tr))
            pd.DataFrame(rows).to_csv(path, mode='a', header=not (os.path.exists(path) and os.path.getsize(path) > 0),
                                      index=False)
            print(f'[fold {fold}, {n} training runs, subset {rep}] {time.time() - t0:.0f} s', flush=True)
    summarize(a.out)


if __name__ == '__main__':
    main()
