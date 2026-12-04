#!/usr/bin/env python
"""
aggregate_cv.py -- pool cross-validation folds of train_mf_compare.py and compare models.

Each fold is an ordinary run folder made with
    python train_mf_compare.py --split-mode cv --cv-folds 5 --cv-fold <i> --tag <TAG> ...
Runs are grouped by --tag. With K folds every run is a test run exactly once, so a complete
group gives a test error for every run (35 for the full data set).

Reads config.json and metrics.json (no torch, no data). Per-run RMSE is taken from metrics.json
when present (runs made after it was added); for older runs it is recomputed once from results.pkl
(numpy only) and cached next to it as rmse_per_run.json.

    python aggregate_cv.py                                   # table of all tags
    python aggregate_cv.py --tags base_full prog_2d_first    # selected tags
    python aggregate_cv.py --compare base_full:baseline prog_2d_first:progressive_L2
    python aggregate_cv.py --csv cv_summary.csv

Metrics per (tag, model):
  runs       number of test runs covered (35 = all folds complete)
  MAE        mean over test runs of the ensemble-mean MAE (deg C)  -- the headline number
  RMSE       mean over test runs of the ensemble-mean RMSE (deg C); same averaging as MAE, so it
             matches the paired comparison
  fold sd    standard deviation of the per-fold MAE / RMSE
  member     mean single-member MAE / RMSE over all folds
--compare A B: paired comparison over the test runs both cover, once on per-run MAE and once on
per-run RMSE: mean difference (A - B) with a bootstrap 95 % CI over runs, how many runs A is better
on, and a Wilcoxon signed-rank p-value (if scipy is installed). The runs of a fold share one trained
ensemble and the folds' training sets overlap, so the run-level CI and p-value are conditional on the
trained models: they ignore variation from the training data and training randomness. The corrected
resampled t-test over the K per-fold mean differences (Nadeau & Bengio 2003: variance inflated by
1/K + n_test/n_train, K - 1 degrees of freedom) accounts for that and is the one to quote for
small differences; it has little power with K = 5.

If a tag has more than one finished run for a fold (a rerun), only the newest is used and a warning
is printed; a warning is also printed when the folds of a tag were made with different settings.
"""
import argparse
import csv
import glob
import json
import os
import sys
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path[:0] = [_ROOT, _HERE]
os.chdir(_ROOT)   # relative paths (data/, results/, --out) are from the repository root
import pickle
from collections import defaultdict

import numpy as np


def load_groups(out):
    groups = defaultdict(list)       # tag -> list of (fold, folds, run_dir, args, metrics)
    for d in sorted(glob.glob(os.path.join(out, 'run_*'))):
        cp, mp = os.path.join(d, 'config.json'), os.path.join(d, 'metrics.json')
        if not os.path.exists(cp):
            continue
        a = json.load(open(cp))['args']
        if a.get('split_mode') != 'cv' or not a.get('tag'):
            continue
        m = json.load(open(mp)) if os.path.exists(mp) else None
        groups[a['tag']].append((a['cv_fold'], a['cv_folds'], d, a, m))
    return groups


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        pass


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):        # read results.pkl without torch
        if module.startswith('torch'):
            return _Stub
        return super().find_class(module, name)


def rmse_per_run(run_dir, m):
    """{model: {run: ensemble-mean RMSE}} for one run folder, or None if it cannot be had."""
    if all('rmse_per_run_C' in v['ensemble_mean'] for v in m.values()):
        return {model: v['ensemble_mean']['rmse_per_run_C'] for model, v in m.items()}
    cache = os.path.join(run_dir, 'rmse_per_run.json')
    if os.path.exists(cache):
        return json.load(open(cache))
    pkl = os.path.join(run_dir, 'results.pkl')
    if not os.path.exists(pkl):
        return None
    R = _Unpickler(open(pkl, 'rb')).load()
    runs, T_ref, P = list(R['runs']['test']), np.asarray(R['T_3d_test']), np.asarray(R['POM_3d'])
    out = {}
    for model, by_split in R['preds'].items():
        T_hat = np.einsum('ip,kjp->ijk', P, np.asarray(by_split['test']).mean(0))
        err = T_hat - T_ref                                  # (nodes, T, runs)
        mae = {r: float(np.abs(err[:, :, i]).mean()) for i, r in enumerate(runs)}
        ref = m[model]['ensemble_mean']['mae_per_run_C']
        if any(abs(mae[r] - ref[r]) > 1e-6 * max(1.0, ref[r]) for r in runs):
            raise RuntimeError(f'{run_dir}: recomputed MAE does not match metrics.json for {model}')
        out[model] = {r: float(np.sqrt((err[:, :, i] ** 2).mean())) for i, r in enumerate(runs)}
    try:
        json.dump(out, open(cache, 'w'), indent=1)
    except OSError:
        pass
    return out


# args that may differ between the folds of one tag without changing the experiment
_FOLD_ARGS = {'cv_fold', 'device', 'out', 'resume', 'log_every', 'allow_tf32'}


def group_table(tag, folds):
    k = folds[0][1]
    latest = {}                      # fold -> newest finished run (run_<timestamp> folders sort by time)
    for entry in folds:
        f, m = entry[0], entry[4]
        if m is None:
            continue
        if f in latest:
            print(f'[warn] {tag}: fold {f} finished more than once; using {os.path.basename(entry[2])}, '
                  f'ignoring {os.path.basename(latest[f][2])}')
        latest[f] = entry
    used = [latest[f] for f in sorted(latest)]
    if used:
        ref = used[0][3]
        diff = sorted(key for _, _, _, a, _ in used[1:] for key in set(a) | set(ref)
                      if key not in _FOLD_ARGS and a.get(key) != ref.get(key))
        if diff:
            print(f'[warn] {tag}: folds were run with different settings: {sorted(set(diff))}')
    done = sorted(latest)
    missing = sorted(set(range(k)) - set(done))
    per_model = defaultdict(lambda: {'per_run': {}, 'per_run_rmse': {}, 'fold_of': {}, 'fold_mae': [],
                                     'fold_rmse': [], 'member': [], 'member_rmse': [], 'rmse_complete': True})
    for f, _, d, a, m in used:
        rr = rmse_per_run(d, m)
        for model, v in m.items():
            pm = per_model[model]
            pm['per_run'].update(v['ensemble_mean']['mae_per_run_C'])
            pm['fold_of'].update({r: f for r in v['ensemble_mean']['mae_per_run_C']})
            pm['fold_mae'].append(v['ensemble_mean']['mae_C'])
            pm['fold_rmse'].append(v['ensemble_mean']['rmse_C'])
            pm['member'] += [x['mae_C'] for x in v['members']]
            pm['member_rmse'] += [x['rmse_C'] for x in v['members']]
            if rr is None or model not in rr:
                pm['rmse_complete'] = False
            else:
                pm['per_run_rmse'].update(rr[model])
    return k, done, missing, per_model


def corrected_ttest(fold_diffs, test_train_ratio):
    """Nadeau & Bengio corrected resampled t-test on per-fold mean differences: (t, two-sided p)."""
    d = np.asarray(fold_diffs, dtype=float)
    k = len(d)
    if k < 2:
        return None, None
    var = d.var(ddof=1) * (1.0 / k + test_train_ratio)
    if var == 0:
        return None, None
    t = d.mean() / np.sqrt(var)
    try:
        from scipy.stats import t as t_dist
        return float(t), float(2 * t_dist.sf(abs(t), k - 1))
    except Exception:
        return float(t), None


def paired(a, b, fold_of=None, test_train_ratio=None, n_boot=10000, seed=0):
    runs = sorted(set(a) & set(b))
    x = np.array([a[r] for r in runs]); y = np.array([b[r] for r in runs])
    d = x - y
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(x, y).pvalue)
    except Exception:
        p = None
    out = dict(n=len(runs), mean_a=float(x.mean()), mean_b=float(y.mean()), diff=float(d.mean()),
               ci=(float(lo), float(hi)), a_better=int((d < 0).sum()), p=p, t_fold=None, p_fold=None)
    if fold_of is not None and test_train_ratio is not None:
        folds = sorted({fold_of[r] for r in runs})
        fd = [d[[fold_of[r] == f for r in runs]].mean() for f in folds]
        out['k'] = len(folds)
        out['t_fold'], out['p_fold'] = corrected_ttest(fd, test_train_ratio)
    return out


def test_train_ratio(args, n_test):
    """n_test / n_train of one CV fold, with the validation runs split off the rest as in
    mf_torch.data (val_size of the non-test runs)."""
    n_runs = len(args.get('runs') or []) or 35
    n_val = int(round(args.get('val_size', 0.2) * (n_runs - n_test)))
    return n_test / max(1, n_runs - n_test - n_val)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='results/mf_compare')
    ap.add_argument('--tags', nargs='*', help='only these tags (default: all)')
    ap.add_argument('--compare', nargs='*', metavar='TAG:MODEL',
                    help='pairs of TAG:MODEL to compare (A B [C D ...])')
    ap.add_argument('--csv', default=None)
    a = ap.parse_args()

    groups = load_groups(a.out)
    if not groups:
        print(f'no cross-validation runs (split_mode cv with --tag) found in {a.out}')
        return
    tags = a.tags or sorted(groups)
    rows, per_run_by, per_run_rmse_by, fold_of_by, ratio_by = [], {}, {}, {}, {}
    for tag in tags:
        if tag not in groups:
            print(f'[skip] tag {tag!r} not found'); continue
        k, done, missing, per_model = group_table(tag, groups[tag])
        status = 'complete' if not missing else f'missing folds {missing}'
        for model, pm in per_model.items():
            per_run_by[f'{tag}:{model}'] = pm['per_run']
            fold_of_by[f'{tag}:{model}'] = pm['fold_of']
            n_test = max(1, round(len(pm['per_run']) / max(1, len(done))))
            ratio_by[f'{tag}:{model}'] = test_train_ratio(groups[tag][0][3], n_test)
            if pm['rmse_complete']:
                per_run_rmse_by[f'{tag}:{model}'] = pm['per_run_rmse']
                rmse = np.mean(list(pm['per_run_rmse'].values()))
            else:                       # fold-level values only: approximate
                rmse = np.mean(pm['fold_rmse'])
            rows.append({'tag': tag, 'model': model, 'folds': f'{len(done)}/{k}', 'runs': len(pm['per_run']),
                         'MAE_C': round(float(np.mean(list(pm['per_run'].values()))), 2),
                         'RMSE_C': round(float(rmse), 2),
                         'fold_sd_MAE_C': round(float(np.std(pm['fold_mae'])), 2),
                         'fold_sd_RMSE_C': round(float(np.std(pm['fold_rmse'])), 2),
                         'member_MAE_C': round(float(np.mean(pm['member'])), 2),
                         'member_RMSE_C': round(float(np.mean(pm['member_rmse'])), 2),
                         'status': status})
    if rows:
        cols = list(rows[0])
        w = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
        print('  '.join(c.ljust(w[c]) for c in cols)); print('  '.join('-' * w[c] for c in cols))
        for r in rows:
            print('  '.join(str(r[c]).ljust(w[c]) for c in cols))
        if a.csv:
            with open(a.csv, 'w', newline='') as fh:
                wr = csv.DictWriter(fh, fieldnames=cols); wr.writeheader(); wr.writerows(rows)
            print(f'wrote {a.csv}')

    if a.compare:
        if len(a.compare) % 2:
            raise SystemExit('--compare needs pairs: TAG_A:MODEL_A TAG_B:MODEL_B ...')
        print('\npaired comparison over common test runs (diff = A - B; negative = A better)')
        for A, B in zip(a.compare[::2], a.compare[1::2]):
            if A not in per_run_by or B not in per_run_by:
                print(f'  {A} vs {B}: not found (available: {sorted(per_run_by)})'); continue
            print(f'  {A}  vs  {B}:')
            for label, by in (('MAE ', per_run_by), ('RMSE', per_run_rmse_by)):
                if A not in by or B not in by:
                    print(f'    {label}: per-run values not available (results.pkl missing)'); continue
                same_folds = all(fold_of_by[A].get(r) == fold_of_by[B].get(r) for r in set(by[A]) & set(by[B]))
                r = paired(by[A], by[B], fold_of_by[A] if same_folds else None, ratio_by[A])
                p = f"{r['p']:.3g}" if r['p'] is not None else 'n/a (scipy missing)'
                pf = ('n/a (folds differ)' if not same_folds else
                      'n/a' if r['p_fold'] is None else f"{r['p_fold']:.3g} (t={r['t_fold']:+.2f}, K={r['k']})")
                print(f"    {label}: n={r['n']}  {r['mean_a']:.2f} vs {r['mean_b']:.2f}  "
                      f"diff {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]  "
                      f"A better on {r['a_better']}/{r['n']} runs  Wilcoxon p={p} (given the trained models)  "
                      f"corrected fold t-test p={pf}")


if __name__ == '__main__':
    main()
