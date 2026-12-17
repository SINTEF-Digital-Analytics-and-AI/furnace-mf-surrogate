#!/usr/bin/env python
"""
run_pod_sweep.py -- how much room is left in the POD basis?

Compares two formulations of MF-POD for several numbers of HF POD modes:

  A  current formulation   inputs net_energy + lf_on_hf_pod (nearest-neighbour lift), target HF - LF
  B  linear lift           inputs net_energy + lf_lin_pod   (lagged ridge regression),  target HF - W.LF

plus the no-network references (nearest-neighbour lift alone, linear lift alone, POD truncation floor),
under run-level cross-validation (same folds as train_mf_compare.py --split-mode cv). Same data pipeline,
network (MFPODLSTM, dropout 0), trainer (AMSGrad, batch 37, L2 1e-6, early stopping) and seeds for every mode.

Independent of other experiments: it only reads data/ and writes under --out (default
results/pod_sweep). Checkpoints are per (mode, fold, model, member), so a rerun resumes, and folds can
run in parallel processes:

  python run_pod_sweep.py --modes 16 32 48 --folds 0 1 2 3 4 --members 10 --device auto
  for f in 0 1 2 3 4; do python run_pod_sweep.py --folds $f --device cuda & done; wait
  python run_pod_sweep.py --summary-only            # aggregate whatever has been written so far

Improved linear lift: also regress on the 2D field's own POD
basis and use a smaller ridge penalty. Use a separate --out, since the lift changes model B and the
references (the script refuses to reuse a directory written with other lift settings):

  for f in 0 1 2 3 4; do python run_pod_sweep.py --folds $f --methods B --lin-lift-2d-modes 64 \
      --lin-lift-ridge 1e-8 --out results/pod_sweep_lift2d --device cuda & done; wait

Fewer training runs (2026-10-19): --n-train N trains on random subsets of N of the fold's training runs (the same
subsets as lin_lift_ntrain_check.py; --subsets picks which), keeping the fold's validation and test runs. POD
bases and the lift are refitted on the subset. --lift-from <lin_lift_ntrain_check results.csv> gives model B,
per fold / subset / mode count, the lift configuration and ridge chosen there on the validation runs:

  for f in 0 1 2 3 4; do python run_pod_sweep.py --folds $f --modes 48 --n-train 5 --subsets 0 1 2 --members 5 \
      --lift-from results/lin_lift_ntrain/results.csv --out results/pod_sweep_ntrain --device cuda & done; wait

Extrapolation split (Table 6): --split-mode plus_one trains on the 15 regular runs + --plus-one-run
(pw17), validates and tests on the remaining irregular runs (the split
of lin_lift_open_items.py extrap). One "fold", file tag _plus1:

  python run_pod_sweep.py --split-mode plus_one --modes 16 32 48 --methods A B --members 5 --l2 0 \
      --epochs 15000 --patience 300 --lin-lift-lags 0 1 2 4 8 16 32 --lin-lift-2d-modes 64 --lin-lift-ridge 1e-10 \
      --out results/pod_sweep_extrap_l20 --device cuda

Whitened dense model (not in the paper): methods E (linear only) and F (linear + MLP) on 'lift_x_white':

  for f in 0 1 2 3 4; do python run_pod_sweep.py --folds $f --modes 48 --methods E F --members 5 --l2 0 \
      --epochs 15000 --patience 1000 --lin-lift-lags 0 1 2 4 8 16 32 --lin-lift-2d-modes 64 --lin-lift-ridge 1e-10 \
      --out results/exp1_dense_whitened --device cuda & done; wait

Outputs: <out>/by_run.csv (one row per mode, fold, model, test run: MAE, RMSE, p99, p99.9, max),
<out>/summary.csv and a printed table pooled over the test runs of all folds. The rows of the trained networks also
record the window length, L2 penalty, epoch limit and patience (added after the runs in results/ were made; their
settings are the ones in reproduce.sh).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path[:0] = [_ROOT, _HERE]
os.chdir(_ROOT)   # relative paths (data/, results/, --out) are from the repository root
from mf_torch.data import DataConfig, build_dataset                               # noqa: E402
from mf_torch.training import TrainConfig, fit, predict, resolve_device            # noqa: E402
from mf_torch.models import MFPODLSTM, LiftFeatureMLP                              # noqa: E402

CONFIGS = {
    'A: NN lift, HF-LF':       dict(inputs=['net_energy', 'lf_on_hf_pod'], target='hf_minus_lf'),
    'B: linear lift, HF-W.LF': dict(inputs=['net_energy', 'lf_lin_pod'],   target='hf_minus_lin'),
    # networks given the lift's information (need --lin-lift-2d-modes > 0): C is in Table 4, D is not in the paper
    'C: NN lift + 2D basis, HF-LF': dict(inputs=['net_energy', 'lf_on_hf_pod', 'lf2d_lift'], target='hf_minus_lf'),
    'D: dense on lift features, HF': dict(inputs=['lift_x'], target='hf', model='dense'),
    # variants of D, not in the paper: PCA-whitened lift features, residual target; E is the linear map alone,
    # trained by gradient descent, and should reproduce the lift (its exact least-squares solution)
    'E: linear on whitened lift features, HF-LF': dict(inputs=['lift_x_white'], target='hf_minus_lf',
                                                      model='dense', layers=0),
    'F: dense on whitened lift features, HF-LF':  dict(inputs=['lift_x_white'], target='hf_minus_lf',
                                                      model='dense', layers=2),
}
REFS = {'ref: NN lift alone': 'lf_on_hf_pod', 'ref: linear lift alone': 'lf_lin_pod', 'ref: POD floor': 'hf_pod'}
ORDER = ['ref: NN lift alone', 'ref: linear lift alone'] + list(CONFIGS) + ['ref: POD floor']
BASE_PARAMS = dict(lay=2, nodes=64, lay_dense=1, nodes_dense=32, dropout=0.0)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--modes', type=int, nargs='+', default=[16, 32, 48])
    p.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--cv-folds', type=int, default=5)
    p.add_argument('--split-mode', default='cv', choices=['cv', 'plus_one'],
                   help="cv: run-level folds (--folds); plus_one: regular runs + --plus-one-run train, irregular val/test")
    p.add_argument('--plus-one-run', default='pw17')
    p.add_argument('--members', type=int, default=10)
    p.add_argument('--epochs', type=int, default=2000)
    p.add_argument('--patience', type=int, default=100)
    p.add_argument('--seq-length', type=int, default=10)
    p.add_argument('--lin-lift-lags', type=int, nargs='+', default=[0, 1, 2, 4, 8])
    p.add_argument('--lin-lift-ridge', type=float, default=1e-6)
    p.add_argument('--lin-lift-2d-modes', type=int, default=0,
                   help='extra lift regressors: first k modes of the 2D field on its own POD basis')
    p.add_argument('--lin-lift-crossfit', type=int, default=0,
                   help='out-of-fold lift on the training runs: K groups, -1 = leave-one-run-out, 0 = off '
                        '(in-sample lift, so the HF - W.LF training residual is too small)')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--lr-schedule', default='none', choices=['none', 'plateau'],
                   help='plateau: halve the learning rate after --lr-patience epochs without validation improvement')
    p.add_argument('--lr-patience', type=int, default=30)
    p.add_argument('--l2', type=float, default=1e-6, help='L2 penalty on weight matrices')
    p.add_argument('--target-scale', default='per_mode', choices=['per_mode', 'shared'],
                   help='shared: one scale factor for all modes of the residual target (loss in degC)')
    p.add_argument('--device', default='auto')
    p.add_argument('--methods', nargs='+', default=['A', 'B'], choices=['A', 'B', 'C', 'D', 'E', 'F'],
                   help='C needs --seq-length >= 33 to see the 16 h of history of the lift; D wants --seq-length 1')
    p.add_argument('--n-train', type=int, default=0, help='train on subsets of this many training runs (0 = all)')
    p.add_argument('--subsets', type=int, nargs='+', default=[0], help='which random subsets (with --n-train)')
    p.add_argument('--lift-from', default=None,
                   help="lin_lift_ntrain_check.py results.csv: per-subset lift configuration for model B")
    p.add_argument('--out', default='results/pod_sweep')
    p.add_argument('--summary-only', action='store_true')
    return p.parse_args()


def run_errors(ds, coeffs, split='test'):
    """Per-test-run error statistics of a reconstructed field (°C)."""
    err = np.abs(ds.reconstruct(coeffs) - ds.T_3d[split])          # (nodes, T, runs)
    out = []
    for i, r in enumerate(ds.runs[split]):
        e = err[:, :, i]
        out.append(dict(run=r, mae=e.mean(), rmse=np.sqrt((e ** 2).mean()), p99=np.percentile(e, 99),
                        p999=np.percentile(e, 99.9), max=e.max(), worst_step_mean=e.mean(0).max()))
    return out


def train_member(ds, inputs, target, seed, ck, tcfg, device, model='lstm', layers=2):
    torch.manual_seed(seed); np.random.seed(seed)
    d_in = sum(ds.dim(n) for n in inputs)
    net = (LiftFeatureMLP(d_in, ds.dim('hf_pod'), layers=layers) if model == 'dense'
           else MFPODLSTM(BASE_PARAMS, d_in, ds.dim('hf_pod')))
    if os.path.exists(ck):
        net.load_state_dict(torch.load(ck, weights_only=False, map_location=device)['state_dict'])
        hist = None
    else:
        xw, yw = ds.windows(inputs, target)
        hist = fit(net, xw, yw, ds.inputs('val', inputs), ds.target('val', target), cfg=tcfg, seed=seed)
        torch.save({'state_dict': net.state_dict(), 'history': hist}, ck)
    out = predict(net, ds.inputs('test', inputs), device=device)
    return ds.to_hf_coeffs('test', out, target), hist


def summarize(out_dir):
    files = sorted(glob.glob(os.path.join(out_dir, 'by_run_*.csv')))
    if not files:
        print('nothing written yet under', out_dir); return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(os.path.join(out_dir, 'by_run.csv'), index=False)
    gk = (['n_train'] if 'n_train' in df else []) + ['modes']
    pk = ['fold', 'run'] + (['subset'] if 'subset' in df else [])
    agg = df.groupby(gk + ['model']).agg(
        folds=('fold', 'nunique'), runs=('run', 'count'), members=('members', 'max'),
        mae=('mae', 'mean'), rmse=('rmse', lambda s: np.sqrt((s ** 2).mean())),
        p99=('p99', 'mean'), p999=('p999', 'mean'), max_mean=('max', 'mean'), max_worst=('max', 'max'),
        worst_step_mean=('worst_step_mean', 'mean'))
    agg = agg.reset_index()
    agg['model'] = pd.Categorical(agg['model'], [m for m in ORDER if m in set(agg['model'])], ordered=True)
    agg = agg.sort_values(gk + ['model']).set_index(gk + ['model'])
    agg.to_csv(os.path.join(out_dir, 'summary.csv'))
    pd.set_option('display.width', 220); pd.set_option('display.max_columns', 20)
    print('\nPooled over the test runs of the folds written so far (°C; members = ensemble size):')
    print(agg.round(2).to_string())
    # paired per-run MAE comparisons per mode (printed and written to paired_tests.csv)
    from scipy.stats import wilcoxon
    pairs = [('A', 'B'), ('ref: linear lift alone', 'B'), ('B', 'ref: POD floor')]
    tests = []
    for gval, d in df.groupby(gk):
        gval = gval if isinstance(gval, tuple) else (gval,)
        m = ', '.join(f'{k} {v}' for k, v in zip(gk, gval))
        for x, y in pairs:
            ex = d[d.model.str.startswith(x)].set_index(pk)['mae']
            ey = d[d.model.str.startswith(y)].set_index(pk)['mae']
            diff = (ex - ey).dropna()
            if len(diff) < 2:
                continue
            tests.append(dict(**dict(zip(gk, gval)), x=d[d.model.str.startswith(x)].model.iloc[0],
                              y=d[d.model.str.startswith(y)].model.iloc[0], n=len(diff),
                              mean_diff=diff.mean(), median_diff=diff.median(), y_better=int((diff > 0).sum()),
                              wilcoxon_p=wilcoxon(diff).pvalue))
            if x == 'A':
                print(f'{m}: A - B MAE = {diff.mean():+.3f} °C, B better on {(diff > 0).sum()}/{len(diff)} runs, '
                      f'Wilcoxon p = {tests[-1]["wilcoxon_p"]:.2g}')
    if tests:
        pd.DataFrame(tests).to_csv(os.path.join(out_dir, 'paired_tests.csv'), index=False)
    return agg


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.summary_only:
        summarize(a.out); return
    lift_cfg = dict(lags=list(a.lin_lift_lags), ridge=a.lin_lift_ridge, modes_2d=a.lin_lift_2d_modes)
    if a.lift_from:
        lift_cfg = dict(lift_from=a.lift_from)
    if a.lin_lift_crossfit:
        lift_cfg['crossfit'] = a.lin_lift_crossfit
    cfg_file = os.path.join(a.out, 'lift_config.json')
    if os.path.exists(cfg_file):
        with open(cfg_file) as fh:
            old = json.load(fh)
        if old != lift_cfg:
            sys.exit(f'{a.out} was written with lift settings {old}, now {lift_cfg}: use another --out')
    else:
        # write-then-rename, so a fold launched in parallel never reads a half-written file
        tmp = f'{cfg_file}.{os.getpid()}.tmp'
        with open(tmp, 'w') as fh:
            json.dump(lift_cfg, fh)
        os.replace(tmp, cfg_file)
    device = resolve_device(a.device)
    tcfg = TrainConfig(epochs=a.epochs, patience=a.patience, lr=1e-3, l2=a.l2, batch_size=37,
                       clipnorm=1.0, amsgrad=True, log_every=0, device=device,
                       lr_schedule=a.lr_schedule, lr_patience=a.lr_patience)
    print(f'device {device}; modes {a.modes}; folds {a.folds}; members {a.members}; epochs {a.epochs}')
    ck_dir = os.path.join(a.out, 'checkpoints'); os.makedirs(ck_dir, exist_ok=True)
    if a.n_train or a.lift_from:
        from lin_lift_ntrain_check import fold_runs, subsets as ntrain_subsets, CONFIGS as NT_CONFIGS
    if a.split_mode == 'plus_one':
        if a.n_train or a.lift_from:
            sys.exit('--split-mode plus_one does not combine with --n-train / --lift-from')
        a.folds = [0]
    lift_tab = pd.read_csv(a.lift_from) if a.lift_from else None
    for fold, modes, n, rep, tr, fr in [
            (fold, modes, n, rep, tr, fr)
            for fold in a.folds
            for fr in [fold_runs(fold, a) if a.n_train else None]
            for n, rep, tr in (ntrain_subsets(fr['train'], [a.n_train], max(a.subsets) + 1, fold)
                               if a.n_train else [(None, None, None)])
            if rep is None or rep in a.subsets
            for modes in a.modes]:
        lags, ridge, k2d = tuple(a.lin_lift_lags), a.lin_lift_ridge, a.lin_lift_2d_modes
        if lift_tab is not None:
            sel = lift_tab[(lift_tab.config == 'tuned') & (lift_tab.fold == fold) & (lift_tab.hf_modes == modes)
                           & (lift_tab.n_train == (n if n is not None else 22)) & (lift_tab.rep == (rep or 0))]
            if len(sel) != 1:
                sys.exit(f'--lift-from: no unique tuned row for fold {fold}, {modes} modes, n {n}, subset {rep}')
            lags, k2d = NT_CONFIGS[sel.chosen.iloc[0]]
            ridge = float(sel.ridge.iloc[0])
        if a.split_mode == 'plus_one':
            split = dict(split_mode='progressive_plus_one', plus_one_run=a.plus_one_run)
        else:
            split = (dict(split_mode='cv', cv_folds=a.cv_folds, cv_fold=fold) if n is None else
                     dict(split_mode='explicit', train_runs=tr, val_runs=fr['val'], test_runs=fr['test']))
        tag = ('_plus1' if a.split_mode == 'plus_one' else '') if n is None else f'_n{n}s{rep}'
        extra = {} if n is None else dict(n_train=n, subset=rep)
        if True:
            t0 = time.time()
            ds = build_dataset(DataConfig(**split, n_pod_3d=modes, n_pod_large=max(64, modes, k2d),
                                          seq_length=a.seq_length, lin_lift_lags=tuple(lags), lin_lift_ridge=ridge,
                                          lin_lift_2d_modes=k2d, lin_lift_crossfit=a.lin_lift_crossfit,
                                          residual_scale=a.target_scale,
                                          seed=a.seed), verbose=False)
            print(f'\n[fold {fold}, {modes} modes{", " + str(n) + " training runs, subset " + str(rep) if n else ""}] '
                  f'dataset in {time.time()-t0:.0f} s; lift lags {list(lags)}, 2D modes {k2d}, ridge {ridge:g}; '
                  f'train runs {len(ds.runs["train"])}, test runs {ds.runs["test"]}')
            if any(k in ('E', 'F') for k in a.methods):
                w = ds.lin_lift['whiten']
                print(f'  whitened lift features: {w["n_kept"]} kept, {w["n_dropped"]} dropped, '
                      f'raw condition number {w["cond_raw"]:.1e}')
            rows = []
            for name, mod in REFS.items():
                for r in run_errors(ds, ds.raw['test'][mod]):
                    rows.append(dict(**extra, modes=modes, fold=fold, model=name, members=0, **r))
            for key in a.methods:
                name = [n for n in CONFIGS if n.startswith(key)][0]
                c = CONFIGS[name]
                preds = []
                for m in range(a.members):
                    ck = os.path.join(ck_dir, f'pod{modes}_f{fold}{tag}_{key}_m{m}.pt')
                    t1 = time.time()
                    pred, hist = train_member(ds, c['inputs'], c['target'], a.seed + m, ck, tcfg, device,
                                              c.get('model', 'lstm'), c.get('layers', 2))
                    preds.append(pred)
                    if hist is not None:
                        print(f'  {name} m{m}: best epoch {hist["best_epoch"]}/{hist["epochs_run"]}, '
                              f'val {hist["best_monitor"]:.2e}, final lr {hist["lr"][-1]:.1e}, {time.time()-t1:.0f} s', flush=True)
                ens = np.mean(preds, axis=0)
                member_mae = np.mean([np.mean([e['mae'] for e in run_errors(ds, p)]) for p in preds])
                for r in run_errors(ds, ens):
                    rows.append(dict(**extra, modes=modes, fold=fold, model=name, members=a.members,
                                     member_mae=member_mae, seq_length=a.seq_length, l2=a.l2, max_epochs=a.epochs,
                                     patience=a.patience, **r))
            pd.DataFrame(rows).to_csv(os.path.join(a.out, f'by_run_pod{modes}_f{fold}{tag}.csv'), index=False)
            print(pd.DataFrame(rows).groupby('model')[['mae', 'rmse', 'p999', 'max']].mean()
                  .reindex(ORDER).round(2).to_string())
    summarize(a.out)


if __name__ == '__main__':
    main()
