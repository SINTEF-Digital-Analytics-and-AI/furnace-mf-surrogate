#!/usr/bin/env python
"""
lin_lift_open_items.py -- further studies of the linear lift ALONE (no network).

Same data, region filter, POD (randomized SVD, 64 computed modes, training runs only), nearest-neighbour
embedding, regressors and ridge convention as mf_torch/data.py and lin_lift_ntrain_check.py. The 35 runs are
read once into --cache (npz, outside the repo), so every experiment below takes seconds to minutes.

Every experiment appends to <out>/<name>/results.csv one unit at a time (a fold, or a fold x subset) and
skips finished units, so it can be split over several calls (--budget seconds per call).
--fresh deletes the experiment's results.csv first (the repository ships the finished one of extrap):

  cache      read the 35 COMSOL runs into --cache
  ablation   Table 3 + ridge sensitivity + fold spread: history (now / 4 h / 16 h) x 2D basis (none / 64)
             at 16/32/48 HF modes, 5-fold CV, ridge chosen on the validation runs; the test error of EVERY
             ridge is kept. MAE and RMSE per run.
  nested     learning curve with the lift size (lags 4 h / 16 h, 2D modes 8/16/32/64, ridge) chosen by
             leave-one-run-out INSIDE the n training runs (bases refitted in each inner fold); no
             validation runs are used. Same subsets as lin_lift_ntrain_check.py.
  extrap     unseen schedule types: regular -> irregular, irregular -> regular (selection by
             leave-one-run-out inside the training runs), and the progressive_plus_one split of
             run_pod_sweep.py --split-mode plus_one (Table 6; selection on its validation runs).
  restart    start from a non-uniform field at step s (no history; lags padded with step s), as the
             --restart-eval of train_mf_compare.py, and two fixes: restart-augmented training, and
             augmentation + the start-state 2D coefficients as decaying regressors.
  timing     fit and evaluation time of the lift
  summary    all tables (each <out>/<table>/summary.csv)

  python lin_lift_open_items.py cache
  python lin_lift_open_items.py ablation --budget 150      # repeat until it prints 'all units done'
  python lin_lift_open_items.py summary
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
from mf_torch.data import DataConfig, _split_runs, pod_basis, project  # noqa: E402


def lagged_features(q, lags):
    """As mf_torch.data.lagged_features (edge-padded with the first step, plus a constant 1), but also
    for segments shorter than the longest lag (restarts late in a run)."""
    n_runs, n_t, _ = q.shape
    cols = [q[:, np.maximum(np.arange(n_t) - lag, 0)] for lag in lags]
    cols.append(np.ones((n_runs, n_t, 1), dtype=q.dtype))
    return np.concatenate(cols, axis=-1)

RIDGES = (1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1)
RIDGES_ABLATION = (1e-12,) + RIDGES       # 1e-12 shows that 1e-10 is an interior optimum
LAGS = {'now': (0,), '4h': (0, 1, 2, 4, 8), '16h': (0, 1, 2, 4, 8, 16, 32)}
SIZE_CONFIGS = {f'{h}, 2D {k}': (LAGS[h], k) for h in ('16h', '4h') for k in (8, 16, 32, 64)}
HF_MODES = (16, 32, 48)
REG = [f'pw{i}' for i in range(1, 16)]
IRR = [f'pw{i}' for i in range(16, 36)]


# ------------------------------------------------------------------ data
def load_cache(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def make_cache(path):
    from scipy.spatial import cKDTree
    from mf_torch.paths import DATA_DIR
    from mf_torch.comsol_io import load_and_filter_2d, load_and_filter_3d
    cfg = DataConfig()
    T2, T3 = [], []
    for r in cfg.runs:
        c2, t2, tt2, _ = load_and_filter_2d(r.upper(), region_type=cfg.region_type, data_dir=DATA_DIR,
                                            **cfg.region_kwargs)
        c3, t3, tt3, _ = load_and_filter_3d(r.upper(), region_type=cfg.region_type, data_dir=DATA_DIR,
                                            **cfg.region_kwargs)
        assert np.allclose(tt2, tt3)
        T2.append(t2); T3.append(t3)
    rho_z = np.column_stack([np.hypot(c3[:, 0], c3[:, 1]), c3[:, 2]])
    _, nn = cKDTree(c2).query(rho_z)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, T2=np.stack(T2, 2), T3=np.stack(T3, 2), nn=nn, times=np.asarray(tt3, float),
             runs=np.array(cfg.runs), c3=c3, c2=c2)
    print('cached', path, np.stack(T3, 2).shape)


class Fields:
    """All runs; bases and coefficients for a given set of basis runs."""
    def __init__(self, d):
        self.T2, self.T3, self.nn = d['T2'], d['T3'], d['nn']
        self.runs = [str(r) for r in d['runs']]
        self.pos = {r: i for i, r in enumerate(self.runs)}

    def idx(self, names):
        return np.array([self.pos[r] for r in names], dtype=int)

    def coeffs(self, basis_runs, n3=max(HF_MODES), n2=64):
        b = self.idx(basis_runs)
        P3, _ = pod_basis(self.T3[:, :, b].reshape(self.T3.shape[0], -1, order='F'), n3, 64)
        P2, _ = pod_basis(self.T2[:, :, b].reshape(self.T2.shape[0], -1, order='F'), n2, 64)
        return dict(P3=P3, hf=project(self.T3, P3), lfhf=project(self.T2[self.nn], P3), lf2d=project(self.T2, P2))


def features(C, hf, k):
    parts = [C['lfhf'][..., :hf]] + ([C['lf2d'][..., :k]] if k else [])
    return np.concatenate(parts, -1)


# ------------------------------------------------------------------ regression (as fit_linear_lift)
def fit_rows(X, Y, ridges):
    """X (N, d) already lagged incl. constant, Y (N, p). One W per ridge; same scaling and penalty
    convention as mf_torch.data.fit_linear_lift."""
    s = np.max(np.abs(X), 0); s = np.where(s == 0, 1.0, s)
    Xs = X / s
    G = Xs.T @ Xs; b = Xs.T @ Y
    m = np.mean(np.diag(G)); I = np.eye(G.shape[0])
    return [dict(W=np.linalg.solve(G + r * m * I, b), s=s, ridge=r) for r in ridges]


def fit(Xr, Yr, lags, ridges):
    X = lagged_features(Xr, lags)
    return fit_rows(X.reshape(-1, X.shape[-1]), Yr.reshape(-1, Yr.shape[-1]), ridges)


def apply(L, Xr, lags):
    return (lagged_features(Xr, lags) / L['s']) @ L['W']


def field_err(P, C, T):
    """P (N, p), C (R, T, p), T (N, T, R) -> per-run MAE, RMSE, max (degC)."""
    E = np.einsum('ip,kjp->ijk', P, C) - T
    A = np.abs(E)
    return A.mean((0, 1)), np.sqrt((E ** 2).mean((0, 1))), A.max((0, 1))


def cv_split(fold):
    idx = _split_runs(DataConfig(split_mode='cv', cv_folds=5, cv_fold=fold, seed=7))
    runs = DataConfig().runs
    return {s: [runs[i] for i in v] for s, v in idx.items()}


# ------------------------------------------------------------------ bookkeeping
class Units:
    def __init__(self, out, name, budget, fresh=False):
        self.dir = os.path.join(out, name); os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, 'results.csv')
        self.done = set()
        if fresh and os.path.exists(self.path):
            os.remove(self.path)
        if os.path.exists(self.path) and os.path.getsize(self.path):
            self.done = set(pd.read_csv(self.path, usecols=['unit'])['unit'].astype(str))
        self.t0, self.budget, self.left = time.time(), budget, 0

    def todo(self, unit):
        if unit in self.done:
            return False
        if time.time() - self.t0 > self.budget:
            self.left += 1
            return False
        return True

    def save(self, unit, rows):
        for r in rows:
            r['unit'] = unit
        p = self.path
        pd.DataFrame(rows).to_csv(p, mode='a', header=not (os.path.exists(p) and os.path.getsize(p)), index=False)
        self.done.add(unit)
        print(f'  {unit} done ({time.time() - self.t0:.0f} s)', flush=True)

    def finish(self):
        print('all units done' if self.left == 0 else f'{self.left} unit(s) left: run again', flush=True)


# ------------------------------------------------------------------ experiments
def ablation(F, a):
    U = Units(a.out, 'ablation', a.budget, a.fresh)
    for fold in range(5):
        unit = f'f{fold}'
        if not U.todo(unit):
            continue
        sp = cv_split(fold)
        C = F.coeffs(sp['train'])
        tr, va, te = (F.idx(sp[s]) for s in ('train', 'val', 'test'))
        rows = []
        for hf in HF_MODES:
            P = C['P3'][:, :hf]
            m, r, x = field_err(P, C['hf'][te][..., :hf], F.T3[:, :, te])
            rows += [dict(fold=fold, hf_modes=hf, history='-', basis='POD floor', ridge=np.nan, val_mae=np.nan,
                          run=F.runs[i], mae=m[j], rmse=r[j], max=x[j]) for j, i in enumerate(te)]
            for h, lags in LAGS.items():
                for basis, k in (('HF basis only', 0), ('HF + 2D 64', 64)):
                    X = features(C, hf, k)
                    for L in fit(X[tr], C['hf'][tr][..., :hf], lags, RIDGES_ABLATION):
                        v = field_err(P, apply(L, X[va], lags), F.T3[:, :, va])[0].mean()
                        m, r, x = field_err(P, apply(L, X[te], lags), F.T3[:, :, te])
                        rows += [dict(fold=fold, hf_modes=hf, history=h, basis=basis, ridge=L['ridge'], val_mae=v,
                                      run=F.runs[i], mae=m[j], rmse=r[j], max=x[j]) for j, i in enumerate(te)]
        U.save(unit, rows)
    U.finish()


def loo_select(F, train, hf_list, configs, ridges):
    """Leave-one-run-out inside `train` (bases refitted per inner fold). Returns
    {hf: (config, ridge, inner_mae)} minimising the mean inner MAE."""
    score = {}
    for j, held in enumerate(train):
        rest = [r for r in train if r != held]
        C = F.coeffs(rest)
        ti, hi = F.idx(rest), F.idx([held])
        for hf in hf_list:
            P = C['P3'][:, :hf]
            for name, (lags, k) in configs.items():
                X = features(C, hf, k)
                for L in fit(X[ti], C['hf'][ti][..., :hf], lags, ridges):
                    e = field_err(P, apply(L, X[hi], lags), F.T3[:, :, hi])[0][0]
                    score.setdefault((hf, name, L['ridge']), []).append(e)
    best = {}
    for (hf, name, rg), v in score.items():
        mv = float(np.mean(v))
        if hf not in best or mv < best[hf][2]:
            best[hf] = (name, rg, mv)
    return best


def fit_eval(F, train, test, hf, name, ridge, configs=SIZE_CONFIGS):
    C = F.coeffs(train)
    lags, k = configs[name]
    tr, te = F.idx(train), F.idx(test)
    X = features(C, hf, k)
    L = fit(X[tr], C['hf'][tr][..., :hf], lags, [ridge])[0]
    P = C['P3'][:, :hf]
    m, r, x = field_err(P, apply(L, X[te], lags), F.T3[:, :, te])
    fm, fr, fx = field_err(P, C['hf'][te][..., :hf], F.T3[:, :, te])
    return [dict(run=F.runs[i], mae=m[j], rmse=r[j], max=x[j], floor_mae=fm[j]) for j, i in enumerate(te)]


def nested(F, a):
    U = Units(a.out, 'nested', a.budget, a.fresh)
    for fold in range(5):
        sp = cv_split(fold)
        train = sp['train']
        for n in a.sizes:
            reps = [(0, list(train))] if n >= len(train) else \
                [(rep, sorted(np.random.default_rng(1000 * fold + 10 * n + rep).choice(train, n, replace=False).tolist()))
                 for rep in range(a.repeats)]
            for rep, tr in reps:
                unit = f'f{fold}_n{min(n, len(train))}_r{rep}'
                if not U.todo(unit):
                    continue
                best = loo_select(F, tr, HF_MODES, SIZE_CONFIGS, RIDGES)
                rows = []
                for hf, (name, rg, inner) in best.items():
                    for r in fit_eval(F, tr, sp['test'], hf, name, rg):
                        rows.append(dict(fold=fold, n_train=len(tr), rep=rep, hf_modes=hf, chosen=name, ridge=rg,
                                         inner_mae=inner, train_runs=' '.join(tr), **r))
                U.save(unit, rows)
    U.finish()


def extrap(F, a):
    U = Units(a.out, 'extrap', a.budget, a.fresh)
    cfg = DataConfig(split_mode='progressive_plus_one', plus_one_run='pw17', seed=7)
    idx = _split_runs(cfg)
    po = {s: [cfg.runs[i] for i in v] for s, v in idx.items()}
    splits = {'regular -> irregular': (REG, IRR, None), 'irregular -> regular': (IRR, REG, None),
              'LSTM split (regular + pw17)': (po['train'], po['test'], po['val'])}
    for name, (train, test, val) in splits.items():
        unit = name
        if not U.todo(unit):
            continue
        rows = []
        if val is None:
            best = loo_select(F, train, HF_MODES, SIZE_CONFIGS, RIDGES)
        else:   # select on the validation runs, as the LSTM run did for early stopping
            C = F.coeffs(train); tr, va = F.idx(train), F.idx(val); best = {}
            for hf in HF_MODES:
                P = C['P3'][:, :hf]
                for cn, (lags, k) in SIZE_CONFIGS.items():
                    X = features(C, hf, k)
                    for L in fit(X[tr], C['hf'][tr][..., :hf], lags, RIDGES):
                        v = field_err(P, apply(L, X[va], lags), F.T3[:, :, va])[0].mean()
                        if hf not in best or v < best[hf][2]:
                            best[hf] = (cn, L['ridge'], v)
        for hf, (cn, rg, sel) in best.items():
            for r in fit_eval(F, train, test, hf, cn, rg):
                rows.append(dict(split=name, n_train=len(train), hf_modes=hf, chosen=cn, ridge=rg, sel_mae=sel, **r))
        U.save(unit, rows)
    U.finish()


def restart(F, a):
    """Lift 16 h, 2D 64 (the headline configuration), ridge chosen on validation for the plain fit."""
    U = Units(a.out, 'restart', a.budget, a.fresh)
    lags, k = LAGS['16h'], 64
    taus = (4, 16)                       # decay of the start-state regressors, in steps (2 h, 8 h)

    def init_feats(Xr, s):
        """start-state regressors for a run segment that starts at its step 0: the 2D coefficients at the
        start, times exp(-t/tau) per tau."""
        t = np.arange(Xr.shape[1])[None, :, None]
        return np.concatenate([Xr[:, :1] * np.exp(-t / tau) for tau in taus], -1)

    def rows_of(Xr, Yr, starts, with_init):
        Xs, Ys = [], []
        for s in starts:
            seg = Xr[:, s:]
            X = lagged_features(seg, lags)
            if with_init:
                X = np.concatenate([X, init_feats(seg, s)], -1)
            Xs.append(X.reshape(-1, X.shape[-1])); Ys.append(Yr[:, s:].reshape(-1, Yr.shape[-1]))
        return np.concatenate(Xs), np.concatenate(Ys)

    def predict(L, Xr, s, with_init):
        seg = Xr[:, s:]
        X = lagged_features(seg, lags)
        if with_init:
            X = np.concatenate([X, init_feats(seg, s)], -1)
        return (X / L['s']) @ L['W']

    aug_starts = (0, 4, 8, 12, 16, 24, 32, 40)
    for fold in range(5):
        unit = f'f{fold}'
        if not U.todo(unit):
            continue
        sp = cv_split(fold)
        C = F.coeffs(sp['train'])
        tr, va, te = (F.idx(sp[s]) for s in ('train', 'val', 'test'))
        rows = []
        for hf in (32, 48):
            P = C['P3'][:, :hf]
            X = features(C, hf, k); Y = C['hf'][..., :hf]
            variants = {'plain fit': ((0,), False), 'restart-augmented': (aug_starts, False),
                        'augmented + start-state regressors': (aug_starts, True)}
            for vname, (starts, wi) in variants.items():
                Xtr, Ytr = rows_of(X[tr], Y[tr], starts, wi)
                best = None
                for L in fit_rows(Xtr, Ytr, RIDGES):
                    # validation: full-history error + restart error at 10/20/30, equal weight
                    v = [field_err(P, predict(L, X[va], 0, wi), F.T3[:, :, va])[0].mean()]
                    v += [field_err(P, predict(L, X[va], s, wi), F.T3[:, s:, va])[0].mean() for s in a.starts]
                    v = float(np.mean(v)) if starts != (0,) else v[0]
                    if best is None or v < best[0]:
                        best = (v, L)
                v, L = best
                full = predict(L, X[te], 0, wi)
                for s in [0] + list(a.starts):
                    rs = field_err(P, predict(L, X[te], s, wi), F.T3[:, s:, te])
                    same = field_err(P, full[:, s:], F.T3[:, s:, te])
                    for j, i in enumerate(te):
                        rows.append(dict(fold=fold, hf_modes=hf, variant=vname, ridge=L['ridge'], start=s,
                                         run=F.runs[i], mae=rs[0][j], rmse=rs[1][j], same_steps_mae=same[0][j]))
        U.save(unit, rows)
    U.finish()


def timing(F, a):
    out = os.path.join(a.out, 'timing'); os.makedirs(out, exist_ok=True)
    sp = cv_split(0)
    t = time.perf_counter(); C = F.coeffs(sp['train']); t_pod = time.perf_counter() - t
    tr = F.idx(sp['train']); one = F.idx(sp['test'][:1])
    hf, k, lags = 48, 64, LAGS['16h']
    X = features(C, hf, k)
    t = time.perf_counter(); L = fit(X[tr], C['hf'][tr][..., :hf], lags, [1e-8])[0]; t_fit = time.perf_counter() - t
    P = C['P3'][:, :hf]
    n3_full = 21042
    Pfull = np.random.default_rng(0).standard_normal((n3_full, hf))
    T2 = F.T2[:, :, one]; nn = F.nn
    def run_once(Pout):
        # online: 2D field of one 30 h run -> 3D field, from the raw 2D nodal values
        lfhf = np.einsum('ijk,ip->kjp', T2[nn], P)
        lf2d = np.einsum('ijk,ip->kjp', T2, C_P2)
        Xr = np.concatenate([lfhf, lf2d], -1)
        c = apply(L, Xr, lags)
        return np.einsum('ip,kjp->ijk', Pout, c)
    C_P2 = pod_basis(F.T2[:, :, tr].reshape(F.T2.shape[0], -1, order='F'), k, 64)[0]
    res = []
    for label, Pout in (('5,451 nodes (evaluated region)', P), ('21,042 nodes (full 3D sector)', Pfull)):
        run_once(Pout)
        n = 50; t = time.perf_counter()
        for _ in range(n):
            run_once(Pout)
        dt = (time.perf_counter() - t) / n
        res.append(dict(item=f'lift: one 30 h run (61 steps), 2D field -> 3D field on {label}', seconds=dt))
    # one step online
    Xr = np.concatenate([np.einsum('ijk,ip->kjp', T2[nn], P), np.einsum('ijk,ip->kjp', T2, C_P2)], -1)
    lagged = lagged_features(Xr, lags)[0, -1:] / L['s']
    n = 2000; t = time.perf_counter()
    for _ in range(n):
        c = lagged @ L['W']; f = Pfull @ c[0]
    res.append(dict(item='lift: one time step, coefficients + 21,042-node field', seconds=(time.perf_counter() - t) / n))
    res.append(dict(item='lift: fit (22 runs, 785 regressors, one ridge)', seconds=t_fit))
    res.append(dict(item='POD bases (3D 48 + 2D 64 modes) + projections, 35 runs', seconds=t_pod))
    import platform
    df = pd.DataFrame(res); df['machine'] = f'{platform.machine()}, {os.cpu_count()} CPUs, {platform.system()}'
    df.to_csv(os.path.join(out, 'summary.csv'), index=False)
    print(df.to_string(index=False))


# ------------------------------------------------------------------ tables
def wmean_rmse(s):
    return float(np.sqrt((s ** 2).mean()))


def summary(a):
    pd.set_option('display.width', 220)
    o = a.out
    def save(df, name):
        d = os.path.join(o, name); os.makedirs(d, exist_ok=True)
        df.to_csv(os.path.join(d, 'summary.csv'), index=False)
        print(f'\n== {name}\n' + df.round(4).to_string(index=False))

    p = os.path.join(o, 'ablation', 'results.csv')
    if os.path.exists(p):
        d = pd.read_csv(p)
        lift = d[d.basis != 'POD floor']
        # ridge chosen per fold on validation
        key = ['fold', 'hf_modes', 'history', 'basis']
        # selection on the standard grid RIDGES (as lin_lift_lag_check.py), so Table 3 matches the other
        # result files; the extra 1e-12 only enters the ridge-sensitivity table
        v = lift[lift.ridge >= min(RIDGES)].groupby(key + ['ridge']).val_mae.first().reset_index()
        sel = v.loc[v.groupby(key).val_mae.idxmin()][key + ['ridge']]
        chosen = lift.merge(sel, on=key + ['ridge'])
        floor = d[d.basis == 'POD floor']
        t3 = pd.concat([chosen, floor.assign(history='-')])
        g = t3.groupby(['hf_modes', 'basis', 'history'])
        tab = g.agg(runs=('mae', 'size'), mae=('mae', 'mean'), rmse=('rmse', wmean_rmse), max_worst=('max', 'max'),
                    ridge_median=('ridge', 'median')).reset_index()
        save(tab, 'ablation')
        # fold spread of the chosen lift
        f = chosen.groupby(['hf_modes', 'basis', 'history', 'fold']).mae.mean().reset_index()
        fs = f.groupby(['hf_modes', 'basis', 'history']).mae.agg(['mean', 'std', 'min', 'max']).reset_index()
        fs['cv_pct'] = 100 * fs['std'] / fs['mean']
        save(fs, 'ablation_fold_spread')
        # ridge sensitivity for the headline configuration (all ridges, test MAE, mean over folds)
        h = lift[(lift.history == '16h') & (lift.basis == 'HF + 2D 64')]
        rs = h.groupby(['hf_modes', 'ridge']).agg(test_mae=('mae', 'mean'), test_rmse=('rmse', wmean_rmse),
                                                  val_mae=('val_mae', 'mean')).reset_index()
        pf = h.groupby(['hf_modes', 'ridge', 'fold']).mae.mean().unstack('fold')
        rs = rs.merge(pf.add_prefix('fold').reset_index(), on=['hf_modes', 'ridge'])
        save(rs, 'ablation_ridge')

    p = os.path.join(o, 'nested', 'results.csv')
    if os.path.exists(p):
        d = pd.read_csv(p)
        sub = d.groupby(['hf_modes', 'n_train', 'fold', 'rep']).agg(mae=('mae', 'mean'), floor=('floor_mae', 'mean'),
                                                                     chosen=('chosen', 'first'), ridge=('ridge', 'first')).reset_index()
        tab = sub.groupby(['hf_modes', 'n_train']).agg(subsets=('mae', 'size'), test_mae=('mae', 'mean'), test_sd=('mae', 'std'),
                                                       worst_subset=('mae', 'max'), floor=('floor', 'mean')).reset_index()
        tab['rmse'] = d.groupby(['hf_modes', 'n_train']).rmse.apply(wmean_rmse).values
        tab['configs_chosen'] = sub.groupby(['hf_modes', 'n_train']).chosen.agg(lambda c: '; '.join(f'{k} x{v}' for k, v in c.value_counts().items())).values
        ref = os.path.join(o, '..', 'lin_lift_ntrain', 'summary.csv')
        if os.path.exists(ref):
            r = pd.read_csv(ref)
            r = r[r.config == 'tuned'][['hf_modes', 'n_train', 'test_mae']].rename(columns={'test_mae': 'val_selected_mae'})
            tab = tab.merge(r, on=['hf_modes', 'n_train'], how='left')
        save(tab, 'nested')

    p = os.path.join(o, 'extrap', 'results.csv')
    if os.path.exists(p):
        d = pd.read_csv(p)
        tab = d.groupby(['split', 'hf_modes']).agg(test_runs=('mae', 'size'), n_train=('n_train', 'first'), mae=('mae', 'mean'),
                                                  rmse=('rmse', wmean_rmse), max_worst=('max', 'max'), floor=('floor_mae', 'mean'),
                                                  chosen=('chosen', 'first'), ridge=('ridge', 'first')).reset_index()
        # in-distribution reference on the same test runs: CV lift (16 h, 2D 64, ridge on validation)
        pa = os.path.join(o, 'ablation', 'results.csv')
        if os.path.exists(pa):
            ab = pd.read_csv(pa)
            ab = ab[(ab.history == '16h') & (ab.basis == 'HF + 2D 64')]
            key = ['fold', 'hf_modes']
            v = ab.groupby(key + ['ridge']).val_mae.first().reset_index()
            sel = v.loc[v.groupby(key).val_mae.idxmin()][key + ['ridge']]
            cvr = ab.merge(sel, on=key + ['ridge'])
            ref = []
            for _, row in tab.iterrows():
                runs = d[(d.split == row.split) & (d.hf_modes == row.hf_modes)].run
                ref.append(cvr[(cvr.hf_modes == row.hf_modes) & cvr.run.isin(runs)].mae.mean())
            tab['cv_mae_same_runs'] = ref
            tab['ratio'] = tab.mae / tab.cv_mae_same_runs
        save(tab, 'extrap')

    p = os.path.join(o, 'restart', 'results.csv')
    if os.path.exists(p):
        d = pd.read_csv(p)
        tab = d.groupby(['hf_modes', 'variant', 'start']).agg(runs=('mae', 'size'), mae=('mae', 'mean'), rmse=('rmse', wmean_rmse),
                                                             same_steps_mae=('same_steps_mae', 'mean')).reset_index()
        tab['restart_penalty'] = tab.mae - tab.same_steps_mae
        save(tab, 'restart')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['cache', 'ablation', 'nested', 'extrap', 'restart', 'timing', 'summary'])
    p.add_argument('--cache', default=os.path.expanduser('~/.cache/furnace_mf/fields.npz'))
    p.add_argument('--out', default='results/lin_lift_open_items')
    p.add_argument('--fresh', action='store_true', help='recompute: delete <out>/<cmd>/results.csv first')
    p.add_argument('--budget', type=float, default=1e9, help='stop starting new units after this many seconds')
    p.add_argument('--sizes', type=int, nargs='+', default=[5, 10, 22])
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--starts', type=int, nargs='+', default=[10, 20, 30])
    a = p.parse_args()
    if a.cmd == 'cache':
        make_cache(a.cache); return
    if a.cmd == 'summary':
        summary(a); return
    F = Fields(load_cache(a.cache))
    {'ablation': ablation, 'nested': nested, 'extrap': extrap, 'restart': restart, 'timing': timing}[a.cmd](F, a)


if __name__ == '__main__':
    main()
