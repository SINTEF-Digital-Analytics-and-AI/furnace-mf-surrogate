#!/usr/bin/env python
r"""make_numbers.py -- every result number the paper quotes, computed from the result files.

    python analysis/make_numbers.py                    # writes results/numbers.tex + results/paper_numbers.json
    python analysis/make_numbers.py --refresh-fields   # also recompute the 2D-rotated reference level (reads the fields)

In LaTeX: \input{numbers} in the preamble, then \res{key}, e.g. \res{lift-mae-48}. An unknown key prints
??key?? in bold red and gives a LaTeX warning, so a renamed or missing number cannot pass silently.
Never type a result number into the paper by hand: add a key here instead. The table in README.md says which
result folder belongs to which claim. Numbers whose inputs are not in the repository (the COMSOL data and the
large intermediate files) are read from results/large_inputs_cache.json when those inputs are missing.

Needs numpy and pandas only (no scipy, no torch). Paired tests are computed here:
  - Wilcoxon signed-rank, two-sided, exact null distribution (scipy's default for n <= 50 without ties;
    used for larger n too, no ties occur in these data);
  - corrected resampled t-test over the K = 5 per-fold mean differences (Nadeau & Bengio 2003),
    variance x (1/K + n_test/n_train), K - 1 degrees of freedom;
  - bootstrap 95 % CI of the mean difference over runs, as aggregate_cv.paired (seed 0, 10 000 draws).
"""
import argparse
import csv
import datetime
import glob
import importlib.util
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, 'results')
from mf_torch.paths import DATA_DIR  # noqa: E402
K, N_TEST, N_VAL = 5, 7, 6                 # 5-fold CV over 35 runs: 22 train / 6 val / 7 test per fold

VALUES, RAW, SOURCES = {}, {}, {}


# ----------------------------------------------------------------------------- formatting
def num(v, d):
    return f'{v:.{d}f}'


def auto(v):
    """Temperatures: 1 decimal from 10 up, otherwise 2."""
    return num(v, 1 if abs(v) >= 10 else 2)


def signed(v, d):
    return r'\ensuremath{' + f'{v:+.{d}f}' + '}'


def pval(p):
    if p is None or not np.isfinite(p):
        return '--'
    if p >= 0.095:
        return num(p, 2)
    if p >= 0.001:
        return f'{p:.1g}'
    m, e = f'{p:.0e}'.split('e')
    return r'\ensuremath{' + f'{m}\\times10^{{{int(e)}}}' + '}'


def put(key, text, raw=None, src=''):
    if key in VALUES:
        raise KeyError(f'duplicate key {key}')
    VALUES[key], RAW[key], SOURCES[key] = text, raw, src


# ----------------------------------------------------------------------------- statistics
def wilcoxon(x, y):
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[d != 0]
    n = len(d)
    a = np.abs(d)
    if len(np.unique(a)) < n:
        raise ValueError('ties in |differences|: exact Wilcoxon not implemented for ties')
    ranks = np.argsort(np.argsort(a)) + 1
    s = min(ranks[d > 0].sum(), ranks[d < 0].sum())
    c = np.zeros(n * (n + 1) // 2 + 1)
    c[0] = 1.0
    for k in range(1, n + 1):
        c[k:] = c[k:] + c[:-k].copy()
    c /= c.sum()
    return float(min(1.0, 2 * c[:s + 1].sum()))


def t_sf2_dof4(t):
    """Two-sided p of Student's t with 4 degrees of freedom (closed form)."""
    x = 4 / (4 + t * t)
    return 1 - 1.5 * math.sqrt(1 - x) + 0.5 * (1 - x) ** 1.5


def fold_test(d, folds, n_train):
    """Corrected resampled t-test on per-fold mean differences; returns (p, folds where mean d < 0)."""
    fs = sorted(set(folds))
    assert len(fs) == K, fs
    fd = np.array([np.mean([di for di, f in zip(d, folds) if f == g]) for g in fs])
    t = fd.mean() / math.sqrt(fd.var(ddof=1) * (1 / K + N_TEST / n_train))
    return t_sf2_dof4(t), int((fd < 0).sum())


def boot_ci(d, n_boot=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    b = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return np.percentile(b, [2.5, 97.5])


def paired(a, b, fold_of, n_train):
    """a, b: {key: value}; fold_of: {key: fold}. Difference a - b (negative: a better)."""
    keys = sorted(set(a) & set(b))
    x = np.array([a[k] for k in keys]); y = np.array([b[k] for k in keys])
    d = x - y
    p_fold, folds_a = fold_test(d, [fold_of[k] for k in keys], n_train)
    lo, hi = boot_ci(d)
    return dict(n=len(keys), a=x.mean(), b=y.mean(), diff=d.mean(), lo=lo, hi=hi,
                a_better=int((d < 0).sum()), folds_a=folds_a, p_w=wilcoxon(x, y), p_fold=p_fold)


def read_by_run(path, value='mae', **match):
    """{(n_train, subset, fold, run): value} per model from a run_pod_sweep by_run.csv."""
    out = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        if any(str(r.get(k)) != str(v) for k, v in match.items()):
            continue
        key = (r.get('n_train', ''), r.get('subset', ''), int(r['fold']), r['run'])
        out[r['model']][key] = float(r[value])
    return out


def read_by_run_folds(folder, **match):
    """As read_by_run, from the per-fold files by_run_pod*_f*.csv. The folder's by_run.csv holds
    the same rows once run_pod_sweep.py --summary-only has been run."""
    out = defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(folder, 'by_run_pod*_f*.csv'))):
        for model, d in read_by_run(f, **match).items():
            out[model].update(d)
    return out


def fold_of(d):
    return {k: k[2] for k in d}


def mean(d):
    return float(np.mean(list(d.values())))


# ----------------------------------------------------------------------------- blocks
def block_cv16():
    """Table 1: MF-POD vs progressive, 16 modes, L2 1e-6, 5-fold CV (results/mf_compare, aggregate_cv.py)."""
    import aggregate_cv as AG
    src = 'results/mf_compare (aggregate_cv.py)'
    g = AG.load_groups(os.path.join(RES, 'mf_compare'))
    cases = [('2DEP', 'base_2d_all', 'baseline', 'prog_2d_first', 'progressive_L2'),
             ('2DE', 'base_2d_net', 'baseline', 'prog_2d_first', 'progressive_L1'),
             ('2D', 'base_2d', 'baseline', 'prog_2d_first', 'progressive_L0'),
             ('EP', 'base_net_pyro', 'baseline', 'prog_avail', 'progressive_L1'),
             ('E', 'base_net', 'baseline', 'prog_avail', 'progressive_L0')]
    n_train = 35 - N_TEST - N_VAL
    for case, tb, mb, tp, mp in cases:
        _, _, miss_b, pb = AG.group_table(tb, g[tb])
        _, _, miss_p, pp = AG.group_table(tp, g[tp])
        assert not miss_b and not miss_p, (case, miss_b, miss_p)
        b, p = pb[mb], pp[mp]
        for who, m in (('mfpod', b), ('prog', p)):
            for met, key in (('per_run', 'mae'), ('per_run_rmse', 'rmse')):
                v = mean(m[met])
                put(f'cv16-{case}-{who}-{key}', auto(v), v, src)
        r = paired(b['per_run'], p['per_run'], b['fold_of'], n_train)
        dec = 1 if abs(r['diff']) >= 1 else 2
        put(f'cv16-{case}-dmae', signed(r['diff'], dec), r['diff'], src)
        put(f'cv16-{case}-cilo', signed(r['lo'], dec), r['lo'], src)
        put(f'cv16-{case}-cihi', signed(r['hi'], dec), r['hi'], src)
        put(f'cv16-{case}-won', f"{r['a_better']}/{r['n']}", r['a_better'], src)
        put(f'cv16-{case}-folds', f"{r['folds_a']}/{K}", r['folds_a'], src)
        put(f'cv16-{case}-pw', pval(r['p_w']), r['p_w'], src)
        put(f'cv16-{case}-pfold', pval(r['p_fold']), r['p_fold'], src)


def block_signals():
    """Energy-signal study (Table 2): MF-POD, 16 modes, L2 1e-6, 5-fold CV, with net energy (input minus the
    3D cooling energy), cumulative input energy, or instantaneous power (results/mf_compare, aggregate_cv.py)."""
    import aggregate_cv as AG
    src = 'results/mf_compare (aggregate_cv.py)'
    g = AG.load_groups(os.path.join(RES, 'mf_compare'))
    n_train = 35 - N_TEST - N_VAL
    tags = {('2D', 'net'): 'base_2d_net', ('2D', 'inp'): 'base_2d_inp', ('2D', 'pow'): 'base_2d_pow',
            ('none', 'net'): 'base_net', ('none', 'inp'): 'base_inp', ('none', 'pow'): 'base_pow',
            ('P', 'net'): 'base_net_pyro', ('P', 'inp'): 'base_inp_pyro', ('P', 'pow'): 'base_pow_pyro'}
    runs = {}
    for (ctx, sig), tag in tags.items():
        _, _, miss, pm = AG.group_table(tag, g[tag])
        assert not miss, (tag, miss)
        runs[ctx, sig] = pm['baseline']
        for met, key in (('per_run', 'mae'), ('per_run_rmse', 'rmse')):
            v = mean(pm['baseline'][met])
            put(f'sig-{ctx}-{sig}-{key}', auto(v), v, src)
    for ctx in ('2D', 'none', 'P'):
        ref = runs[ctx, 'net']
        for sig in ('inp', 'pow'):
            r = paired(runs[ctx, sig]['per_run'], ref['per_run'], ref['fold_of'], n_train)   # negative: better than net energy
            dec = 1 if abs(r['diff']) >= 1 else 2
            put(f'sig-{ctx}-{sig}-dmae', signed(r['diff'], dec), r['diff'], src)
            put(f'sig-{ctx}-{sig}-won', f"{r['a_better']}/{r['n']}", r['a_better'], src)
            put(f'sig-{ctx}-{sig}-folds', f"{r['folds_a']}/{K}", r['folds_a'], src)
            put(f'sig-{ctx}-{sig}-pw', pval(r['p_w']), r['p_w'], src)
            put(f'sig-{ctx}-{sig}-pfold', pval(r['p_fold']), r['p_fold'], src)


def block_reference(refresh):
    """POD floor at 16 modes and the 2D field rotated to 3D (Fig. 4 dashed lines)."""
    cache = os.path.join(RES, 'paper_reference_levels.json')
    if refresh or not os.path.exists(cache):
        spec = importlib.util.spec_from_file_location('figures', os.path.join(ROOT, 'analysis', 'figures.py'))
        P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
        raw, proj, floor = P.reference_levels()
        json.dump(dict(rot_raw=float(raw), rot_proj16=float(proj), floor16=float(floor)), open(cache, 'w'), indent=1)
    c = json.load(open(cache))
    src = 'analysis/figures.reference_levels (cached in results/paper_reference_levels.json)'
    put('rot-mae', num(c['rot_raw'], 0), c['rot_raw'], src)
    put('rot-proj-mae-16', num(c['rot_proj16'], 0), c['rot_proj16'], src)
    put('floor-mae-16', num(c['floor16'], 2), c['floor16'], src)


def block_ablation():
    """Table 3: lift inputs x history (results/lin_lift_open_items/ablation/summary.csv)."""
    src = 'results/lin_lift_open_items/ablation/summary.csv'
    names = {'HF basis only': 'a', 'HF + 2D 64': 'ab'}
    for r in csv.DictReader(open(os.path.join(ROOT, src))):
        m, v = r['hf_modes'], float(r['mae'])
        assert r['runs'] == '35'
        if r['basis'] == 'POD floor':
            put(f'abl-floor-{m}', num(v, 2), v, src)
        else:
            put(f"abl-{names[r['basis']]}-{r['history']}-{m}", num(v, 2), v, src)
            if r['basis'] == 'HF + 2D 64' and r['history'] == '16h':
                put(f'lift-mae-{m}', num(v, 2), v, src)


def block_mfpod_modes():
    """MF-POD (L2 0) at 16 / 32 / 48 modes against the 16 h lift (Fig. 5a)."""
    src = 'results/pod_sweep_cv_l20 (per-fold files)'
    for m in (16, 32, 48):
        cv = read_by_run_folds(os.path.join(RES, 'pod_sweep_cv_l20'), modes=m)
        a = cv['A: NN lift, HF-LF']
        assert len(a) == 35, (m, len(a))
        r = paired(cv['ref: linear lift alone'], a, fold_of(a), 35 - N_TEST - N_VAL)
        put(f'mfpod-mae-{m}', num(r['b'], 2), r['b'], src)
        put(f'mfpod-ratio-{m}', num(r['b'] / r['a'], 1), r['b'] / r['a'], src)
        put(f'mfpod-won-{m}', f"{r['a_better']}/{r['n']}", r['a_better'], src)      # runs where the lift is better
        put(f'mfpod-pfold-{m}', pval(r['p_fold']), r['p_fold'], src)
    put('cv16-mfpod-noltwo-mae', VALUES['mfpod-mae-16'], RAW['mfpod-mae-16'], src)
    # the same network with an L2 penalty of 1e-6 (10 members, up to 2000 epochs): above 1 degC at every mode count
    src = 'results/pod_sweep_l2_1e-6 (per-fold files)'
    for m in (16, 32, 48):
        a = read_by_run_folds(os.path.join(RES, 'pod_sweep_l2_1e-6'), modes=m)['A: NN lift, HF-LF']
        assert len(a) == 35, (m, len(a))
        put(f'mfpod-ltwo-mae-{m}', num(mean(a), 2), mean(a), src)


def block_info48():
    """Table 4: networks given the lift's information, 48 modes, 5-fold CV, L2 0."""
    n_train = 35 - N_TEST - N_VAL
    cv = read_by_run(os.path.join(RES, 'pod_sweep_cv_l20', 'by_run.csv'), modes=48)
    e2 = read_by_run(os.path.join(RES, 'exp2_mfpod_2dbasis', 'by_run.csv'), modes=48)
    lift = cv['ref: linear lift alone']
    nets = {'mfpod': (cv['A: NN lift, HF-LF'], 'results/pod_sweep_cv_l20'),
            'mfpodb': (e2['C: NN lift + 2D basis, HF-LF'], 'results/exp2_mfpod_2dbasis')}
    prog = defaultdict(dict)
    for d in sorted(glob.glob(os.path.join(RES, 'exp2_progressive_2dbasis', 'run_*'))):
        a = json.load(open(os.path.join(d, 'config.json')))['args']
        m = json.load(open(os.path.join(d, 'metrics.json')))
        for model, v in m.items():
            for run, x in v['ensemble_mean']['mae_per_run_C'].items():
                prog[model][('', '', int(a['cv_fold']), run)] = x
    for lvl in (0, 1, 2):
        nets[f'progL{lvl}'] = (prog[f'progressive_L{lvl}'], 'results/exp2_progressive_2dbasis')
    for name, (vals, src) in nets.items():
        assert len(vals) == 35, (name, len(vals))
        r = paired(lift, vals, fold_of(lift), n_train)
        put(f'info-{name}-mae', num(r['b'], 2), r['b'], src)
        put(f'info-{name}-won', f"{r['a_better']}/{r['n']}", r['a_better'], src)
        put(f'info-{name}-folds', f"{r['folds_a']}/{K}", r['folds_a'], src)
        put(f'info-{name}-pfold', pval(r['p_fold']), r['p_fold'], src)
        put(f'info-{name}-pw', pval(r['p_w']), r['p_w'], src)
    r = paired(nets['mfpodb'][0], nets['mfpod'][0], fold_of(lift), n_train)   # extra inputs vs original inputs
    put('info-mfpodb-vs-mfpod-won', f"{r['a_better']}/{r['n']}", r['a_better'], 'results/exp2_mfpod_2dbasis')
    put('info-mfpodb-vs-mfpod-pfold', pval(r['p_fold']), r['p_fold'], 'results/exp2_mfpod_2dbasis')
    B = cv['B: linear lift, HF-W.LF']
    r = paired(lift, B, fold_of(lift), n_train)
    src = 'results/pod_sweep_cv_l20'
    put('info-lift-mae', num(r['a'], 2), r['a'], src)
    put('info-liftnet-mae', num(r['b'], 3), r['b'], src)
    put('info-liftnet-gain', num(r['diff'], 3), r['diff'], src)                       # lift minus lift + MF-POD
    put('info-liftnet-won', f"{r['a_better']}/{r['n']}", r['a_better'], src)          # runs where the lift alone is better
    put('info-liftnet-better', f"{r['n'] - r['a_better']}/{r['n']}", r['n'] - r['a_better'], src)
    f = mean(cv['ref: POD floor'])
    put('info-floor-mae', num(f, 2), f, src)
    put('floor-mae-48', num(f, 2), f, src)
    a = mean(nets['mfpod'][0])
    put('head-ratio-48', num(a / r['a'], 1), a / r['a'], src)


def block_ntrain():
    """Table 5: training-set size at 48 modes (5 / 10: three subsets per fold; 22 = full CV), L2 0."""
    A = read_by_run(os.path.join(RES, 'pod_sweep_ntrain_l20', 'by_run.csv'), modes=48)
    B = read_by_run(os.path.join(RES, 'pod_sweep_ntrain_l20_B', 'by_run.csv'), modes=48)
    cv = read_by_run(os.path.join(RES, 'pod_sweep_cv_l20', 'by_run.csv'), modes=48)
    for nt in ('5', '10', '22'):
        if nt == '22':
            D, DB, src = cv, cv, 'results/pod_sweep_cv_l20'
            sel = lambda m: m
        else:
            D, DB, src = A, B, 'results/pod_sweep_ntrain_l20 (+ _B for lift + MF-POD)'
            sel = lambda m, nt=nt: {k: v for k, v in m.items() if k[0] == nt}
        lift, net = sel(D['ref: linear lift alone']), sel(D['A: NN lift, HF-LF'])
        both, floor = sel(DB['B: linear lift, HF-W.LF']), sel(D['ref: POD floor'])
        r = paired(lift, net, fold_of(lift), int(nt))
        mb, mf = mean(both), mean(floor)
        put(f'nt{nt}-floor-mae', num(mf, 2), mf, src)
        put(f'nt{nt}-lift-mae', num(r['a'], 2), r['a'], src)
        put(f'nt{nt}-net-mae', num(r['b'], 2), r['b'], src)
        put(f'nt{nt}-liftnet-mae', num(mb, 3 if abs(mb - r['a']) < 0.01 else 2), mb, src)   # 3 decimals when needed to differ
        put(f'nt{nt}-ratio', num(r['b'] / r['a'], 1), r['b'] / r['a'], src)
        put(f'nt{nt}-won', f"{r['a_better']}/{r['n']}", r['a_better'], src)
        put(f'nt{nt}-folds', f"{r['folds_a']}/{K}", r['folds_a'], src)
        put(f'nt{nt}-pfold', pval(r['p_fold']), r['p_fold'], src)


def block_extrap():
    """Table 6: trained on regular + PW17, tested on 10 irregular runs."""
    src_l = 'results/lin_lift_open_items/extrap/results.csv'
    src_n = 'results/pod_sweep_extrap_l20/by_run.csv'
    L, chosen, other = defaultdict(dict), {}, defaultdict(list)
    for r in csv.DictReader(open(os.path.join(ROOT, src_l))):
        if r['split'].startswith('LSTM split'):
            L[int(r['hf_modes'])][r['run']] = float(r['mae'])
            chosen[int(r['hf_modes'])] = r['chosen']
        else:
            other[(r['split'], int(r['hf_modes']))].append(float(r['mae']))
    N = defaultdict(lambda: defaultdict(dict))
    for r in csv.DictReader(open(os.path.join(ROOT, src_n))):
        N[int(r['modes'])][r['model']][r['run']] = float(r['mae'])
    won_all, pmax, nruns = True, 0.0, None
    for m in (16, 32, 48):
        lv, a = L[m], N[m]['A: NN lift, HF-LF']
        runs = sorted(lv)
        nruns = len(runs)
        x = np.array([lv[r] for r in runs]); y = np.array([a[r] for r in runs])
        mr = lambda d: float(np.mean([d[r] for r in runs]))
        put(f'ex-liftval-{m}', num(x.mean(), 2), x.mean(), src_l)
        put(f'ex-lift64-{m}', num(mr(N[m]['ref: linear lift alone']), 2), mr(N[m]['ref: linear lift alone']), src_n)
        put(f'ex-lift64net-{m}', num(mr(N[m]['B: linear lift, HF-W.LF']), 2), mr(N[m]['B: linear lift, HF-W.LF']), src_n)
        put(f'ex-net-{m}', num(y.mean(), 2), y.mean(), src_n)
        put(f'ex-floor-{m}', num(mr(N[m]['ref: POD floor']), 2), mr(N[m]['ref: POD floor']), src_n)
        won = int((x < y).sum()); p = wilcoxon(x, y)
        put(f'ex-won-{m}', f'{won}/{len(runs)}', won, src_l)
        put(f'ex-pw-{m}', pval(p), p, src_l)
        won_all &= won == len(runs); pmax = max(pmax, p)
    two_d = {c.split('2D ')[-1] for c in chosen.values()}
    hist = {c.split(',')[0] for c in chosen.values()}
    if len(two_d) == 1 and len(hist) == 1:
        put('ex-chosen-2d', two_d.pop(), None, src_l)
        put('ex-chosen-hist', hist.pop().replace('h', '\\,h'), None, src_l)
    else:
        print('[warn] extrapolation: the validation-chosen lift size differs between mode counts:', chosen)
    if not won_all:
        print('[warn] extrapolation: the lift does not win every run at every mode count; check the Table 6 caption')
    put('ex-nruns', str(nruns), nruns, src_l)
    put('ex-pw-max', pval(pmax), pmax, src_l)
    for (split, m), v in other.items():
        key = {'regular -> irregular': 'reg2irr', 'irregular -> regular': 'irr2reg'}[split]
        put(f'ex-{key}-{m}', num(float(np.mean(v)), 2), float(np.mean(v)), src_l)


def block_lift_details():
    """Numbers for the method / discussion text on the linear lift."""
    # ridge sensitivity and fold spread (48 modes)
    src = 'results/lin_lift_open_items/ablation_ridge/summary.csv'
    for r in csv.DictReader(open(os.path.join(ROOT, src))):
        if r['hf_modes'] != '48':
            continue
        e = int(round(math.log10(float(r['ridge']))))
        v = float(r['test_mae'])
        put(f'ridge-mae-48-em{-e}', num(v, 2), v, src)
        if e == -10:
            folds = [float(r[f'fold{k}']) for k in range(K)]
            put('lift-fold-min-48', num(min(folds), 2), min(folds), src)
            put('lift-fold-max-48', num(max(folds), 2), max(folds), src)
    # nested selection (no validation runs), 48 modes
    src = 'results/lin_lift_open_items/nested/summary.csv'
    for r in csv.DictReader(open(os.path.join(ROOT, src))):
        if r['hf_modes'] == '48':
            put(f"nested-mae-48-n{r['n_train']}", num(float(r['test_mae']), 2), float(r['test_mae']), src)
    # lag sets, 48 modes
    src = 'results/lin_lift_lags/summary.csv'
    for r in csv.DictReader(open(os.path.join(ROOT, src))):
        if r['hf_modes'] != '48':
            continue
        key = {'0-8 all (4 h)': 'dense4h', '0,1,2,4,8 (current, 4 h)': 'spaced4h',
               '0,1,2,4,8,16,32,48 (24 h)': 'spaced24h'}.get(r['lags'])
        if key:
            put(f'lags-{key}-48', num(float(r['test_mae']), 2), float(r['test_mae']), src)
    # where the LSTM's error sits, by POD mode band (48 modes, L2 0, mean over folds)
    src = 'results/mode_errors_l20_by_fold.csv'
    rows = list(csv.DictReader(open(os.path.join(ROOT, src))))
    for band in ('1-16', '17-32', '33-48'):
        for who, col in (('lstm', 'A'), ('lift', 'lift'), ('rot', 'NNlift')):
            v = float(np.mean([float(r[f'rms_{col}_{band}']) for r in rows]))
            put(f'modes-{who}-{band}', num(v, 2) if v < 10 else num(v, 0), v, src)
    v = float(np.mean([float(r['frac_A_sq_err_modes_1-16']) for r in rows]))
    put('modes-lstm-share-1-16', num(100 * v, 0), 100 * v, src)
    # RMSE at 48 modes (lift vs MF-POD, L2 0)
    cv = read_by_run_folds(os.path.join(RES, 'pod_sweep_cv_l20'), value='rmse', modes=48)
    for who, m in (('lift', 'ref: linear lift alone'), ('mfpod', 'A: NN lift, HF-LF'), ('floor', 'ref: POD floor')):
        v = mean(cv[m])
        put(f'rmse-{who}-48', num(v, 2), v, 'results/pod_sweep_cv_l20 (per-fold files)')


def block_level_order():
    """Progressive network, full freezing, 16 modes: level order 2D first vs availability order."""
    import aggregate_cv as AG
    src = 'results/mf_compare (aggregate_cv.py)'
    g = AG.load_groups(os.path.join(RES, 'mf_compare'))
    first = AG.group_table('prog_2d_first', g['prog_2d_first'])[3]['progressive_L2']
    avail = AG.group_table('prog_avail', g['prog_avail'])[3]['progressive_L2']
    r = paired(first['per_run'], avail['per_run'], first['fold_of'], 35 - N_TEST - N_VAL)
    put('order-avail-mae', auto(r['b']), r['b'], src)
    put('order-first-mae', auto(r['a']), r['a'], src)
    put('order-won', f"{r['a_better']}/{r['n']}", r['a_better'], src)
    put('order-pfold', pval(r['p_fold']), r['p_fold'], src)


def block_errors():
    """Where the lift's remaining error sits (48 modes): results/lin_lift_errors_lag16h/err_hf48_fold*.npz,
    as in lin_lift_error_locations.py (top 0.1 % of |error| per fold; the run start counts as a power change)."""
    src = 'results/lin_lift_errors_lag16h (lin_lift_error_locations.py logic)'
    near, far, total, steps_near, floor_top, lift_top = 0, 0, 0, [], [], []
    cru, cru_nodes = 0, []
    for f in sorted(glob.glob(os.path.join(RES, 'lin_lift_errors_lag16h', 'err_hf48_fold*.npz'))):
        d = np.load(f, allow_pickle=True)
        e, ef, P = np.abs(d['err']), np.abs(d['err_floor']), d['power']
        R, nT = P.shape
        dP = np.abs(np.diff(P, axis=1, prepend=P[:, :1]))
        since = np.zeros_like(P)
        for r in range(R):
            c = 0
            for k in range(nT):
                c = 0 if (k == 0 or dP[r, k] > 1) else c + 1
                since[r, k] = c
        thr = np.percentile(e, 99.9)
        top = e > thr                                  # (N, T, R)
        n_rt = top.sum(0).T                            # (R, T)
        near += n_rt[since <= 2].sum(); far += n_rt[since > 8].sum(); total += n_rt.sum()
        steps_near.append((since <= 2).mean())
        floor_top.append(ef[top].mean()); lift_top.append(e[top].mean())
        c = d['inner'] | d['outer']                    # crucible nodes (central + satellite)
        cru += top[c].sum(); cru_nodes.append(c.mean())
    assert len(steps_near) == K
    put('err-near', num(100 * near / total, 0), 100 * near / total, src)      # pooled over the 5 folds
    put('err-far', num(100 * far / total, 1), 100 * far / total, src)
    put('err-steps-near', num(100 * float(np.mean(steps_near)), 0), 100 * float(np.mean(steps_near)), src)
    put('err-cru-share', num(100 * cru / total, 0), 100 * cru / total, src)
    put('err-cru-nodes', num(100 * float(np.mean(cru_nodes)), 0), 100 * float(np.mean(cru_nodes)), src)
    put('err-top-floor', num(float(np.mean(floor_top)), 1), float(np.mean(floor_top)), src)
    put('err-top-lift', num(float(np.mean(lift_top)), 1), float(np.mean(lift_top)), src)


def block_timing():
    """Table 7 (results/timing_bench/summary.csv)."""
    # surrogates: timing_benchmark.py, all on one machine, real shapes (685 2D nodes -> 5451 evaluated 3D nodes)
    src = 'results/timing_bench/summary.csv (timing_benchmark.py)'
    tb = {r['key']: r for r in csv.DictReader(open(os.path.join(RES, 'timing_bench', 'summary.csv')))}
    def ms(v):
        return num(v, 1) if v < 10 else num(v, 0)
    for key, name in (('lift-48', 'lift'), ('mfpod-16', 'mfpod16'), ('mfpod-48', 'mfpod48'), ('fit-48', 'fit')):
        v = float(tb[key]['seconds'])
        put(f'tim-{name}-ms', ms(1e3 * v), v, src)
    v = float(tb['pod']['seconds'])
    put('tim-pod-s', num(v, 1), v, src)
    cpu = tb['lift-48']['machine'].split(',')[0].replace('(R)', '').replace('  ', ' ')
    put('tim-cpu', cpu, None, src)
    put('tim-ncpu', tb['lift-48']['machine'].split(',')[1].strip().split()[0], None, src)

def block_data():
    """Model and data facts (data, results/mf_compare)."""
    spec = importlib.util.spec_from_file_location('figures', os.path.join(ROOT, 'analysis', 'figures.py'))
    P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
    pmax, e = 0.0, []
    for i in range(1, 36):
        d = P.read_results(f'pw{i}')
        pmax = max(pmax, d['Power 2D (kW)'].max(), d['Power 3D (kW)'].max())
        e += [d['Input Energy 2D (MWh)'].iloc[-1], d['Input Energy 3D (MWh)'].iloc[-1]]
    src = 'data/PW*_Results.csv'
    rel, dnet = 0.0, 0.0                     # cooling energy of the 2D vs the 3D model
    for i in range(1, 36):
        d = P.read_results(f'pw{i}')
        c2, c3 = d['Cooling Energy 2D (MWh)'].values, d['Cooling Energy 3D (MWh)'].values
        rel = max(rel, np.abs(c2 - c3).max() / c3[-1])
        dnet = max(dnet, np.abs((d['Input Energy 2D (MWh)'].values - c2) - (d['Input Energy 3D (MWh)'].values - c3)).max())
    put('cool-2d3d-pct', num(100 * rel, 1), 100 * rel, src + ' (max over runs and times, relative to the final 3D cooling energy)')
    put('net-2d3d-mwh', num(dnet, 2), dnet, src)
    put('pmax-mw', num(pmax / 1e3, 2), pmax / 1e3, src)
    put('enom-mwh', num(10 * pmax / 1e3, 2), 10 * pmax / 1e3, src + ' (10 h at full power)')
    put('emin-mwh', num(min(e), 2), min(e), src)
    put('emax-mwh', num(max(e), 2), max(e), src)
    for dim in (2, 3):
        with open(os.path.join(P.DATA, f'PW1_T{dim}D.csv'), encoding='utf-8') as fh:
            n = next(int(l.split(',')[1]) for l in fh if l.startswith('% Nodes'))
        put(f'nodes-{dim}d', f'{n:,}'.replace(',', '\\,'), n, f'data/PW1_T{dim}D.csv')
    # simulated unreliable pyrometer (as in mf_torch.data with noisy_pyro=True, seed 7, default settings)
    from mf_torch.comsol_io import simulate_unreliable_pyrometer_batch
    pt = np.stack([P.read_results(f'pw{i}')['Pyro 3D (°C)'].values[:61] for i in range(1, 36)])
    noisy = simulate_unreliable_pyrometer_batch(pt, np.arange(61) * 0.5, seed=7)
    dev = (pt - noisy)[pt > 1500.0]
    put('pyro-median-dev', num(float(np.median(dev)), 0), float(np.median(dev)),
        src + ' + mf_torch.comsol_io.simulate_unreliable_pyrometer_batch (seed 7, readings above 1500 degC)')
    src_p = src + ' + mf_torch.comsol_io.simulate_unreliable_pyrometer_batch (seed 7, readings above 1500 degC)'
    v = 100 * float(np.mean(dev >= 90))
    put('pyro-share-low', num(v, 0), v, src_p + ': share 90-100 degC below the truth (%)')
    v = 100 * float(np.mean(dev <= 15))
    put('pyro-share-near', num(v, 0), v, src_p + ': share within 15 degC of the truth (%)')
    step = np.abs(np.diff(pt, axis=1))[pt[:, 1:] > 1500.0]          # change of the true reading into a step above 1500 degC
    v = float(np.median(step))
    put('pyro-step-change', num(v, 0), v, src + ': median |change| of the true 3D pyrometer reading per 0.5 h step, '
                                                'steps above 1500 degC')


def block_eval_nodes():
    """Evaluated node counts (region crucibles_and_wall), from one results.pkl of the CV runs."""
    spec = importlib.util.spec_from_file_location('figures', os.path.join(ROOT, 'analysis', 'figures.py'))
    P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
    r = P.cv_runs('base_2d_all')[0]
    n = r['T_3d_test'].shape[0]
    put('nodes-3d-eval', f'{n:,}'.replace(',', '\\,'), n, 'results/mf_compare results.pkl (region crucibles_and_wall)')
    n2 = r['coords_2d'].shape[0]
    put('nodes-2d-eval', f'{n2:,}'.replace(',', '\\,'), n2, 'results/mf_compare results.pkl (region crucibles_and_wall)')


# Blocks whose inputs are not in the git repository: the COMSOL data, and two large intermediate files (results.pkl of
# the base_2d_all CV runs, the lift's error fields). Without those inputs the keys of a block are read from
# results/large_inputs_cache.json, which a run with the inputs present (re)writes.
EXTERNAL_CACHE = os.path.join(RES, 'large_inputs_cache.json')
EXTERNAL_BLOCKS = {        # block -> [(files, how many must be there)]
    'block_eval_nodes': [(os.path.join(RES, 'mf_compare/run_*_base_2d_all_f[0-4]/results.pkl'), K)],
    'block_errors': [(os.path.join(RES, 'lin_lift_errors_lag16h/err_hf48_fold*.npz'), K)],
    'block_data': [(os.path.join(DATA_DIR, 'PW*_Results.csv'), 35), (os.path.join(DATA_DIR, 'PW1_T[23]D.csv'), 2)],
}


def run_external_blocks():
    cache = json.load(open(EXTERNAL_CACHE)) if os.path.exists(EXTERNAL_CACHE) else {}
    computed = False
    for name, needs in EXTERNAL_BLOCKS.items():
        missing = [os.path.relpath(p, ROOT) for p, n in needs if len(glob.glob(p)) < n]
        if not missing:
            before = set(VALUES)
            globals()[name]()
            cache[name] = {k: dict(text=VALUES[k], value=RAW[k], source=SOURCES[k]) for k in sorted(set(VALUES) - before)}
            computed = True
        else:
            if name not in cache:
                raise FileNotFoundError(f'{name}: {missing} not found and no stored values in {EXTERNAL_CACHE}')
            print(f'[note] {name}: {", ".join(missing)} not found, using the stored values in '
                  f'{os.path.relpath(EXTERNAL_CACHE, ROOT)}')
            for k, v in cache[name].items():
                put(k, v['text'], v['value'], v['source'])
    if computed:
        json.dump(cache, open(EXTERNAL_CACHE, 'w'), indent=1, default=float)


# ----------------------------------------------------------------------------- output
def write(out_tex, out_json):
    stamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    with open(out_tex, 'w') as f:
        f.write(f'% Generated by analysis/make_numbers.py on {stamp}. Do not edit by hand: rerun the script.\n')
        f.write('% Use \\res{key}; the source of each key is in results/paper_numbers.json, overview in README.md.\n')
        f.write('\\makeatletter\n')
        f.write('\\providecommand{\\res}[1]{\\ifcsname res@#1\\endcsname\\csname res@#1\\endcsname'
                '\\else\\textbf{\\textcolor{red}{??#1??}}\\PackageWarning{numbers}{Unknown result key `#1\'}\\fi}\n')
        for k in sorted(VALUES):
            f.write(f'\\@namedef{{res@{k}}}{{{VALUES[k]}}}\n')
        f.write('\\makeatother\n')
    json.dump({k: dict(text=VALUES[k], value=RAW[k], source=SOURCES[k]) for k in sorted(VALUES)},
              open(out_json, 'w'), indent=1, default=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(RES, 'numbers.tex'))
    ap.add_argument('--json', default=os.path.join(RES, 'paper_numbers.json'))
    ap.add_argument('--refresh-fields', action='store_true', help='recompute the 2D-rotated reference level')
    a = ap.parse_args()
    block_cv16(); block_signals(); block_reference(a.refresh_fields); block_ablation(); block_mfpod_modes(); block_info48()
    block_ntrain(); block_extrap(); block_lift_details(); block_level_order(); run_external_blocks()
    block_timing()
    write(a.out, a.json)
    print(f'{len(VALUES)} numbers -> {os.path.relpath(a.out, ROOT)}, {os.path.relpath(a.json, ROOT)}')


if __name__ == '__main__':
    main()
