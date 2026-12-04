#!/usr/bin/env python
"""
lin_lift_error_locations.py -- where do the largest pointwise errors of the improved linear lift occur?

Improved lift = lf_on_hf_pod + 64 modes of the 2D field on its own basis, lags 0,1,2,4,8,16,32 (up to 16 h),
ridge 1e-10 (the configuration in the 'Linear lift' doc as of 19 Oct; the 4 h / 1e-8 version is
--lags 0 1 2 4 8 --ridge 1e-8). Per CV fold and HF mode count it stores the test-run
pointwise errors (pred - true, and POD floor - true) to <out>/err_hf<k>_fold<f>.npz; --analyze then
pools the folds and reports where the large errors are: by region, (rho, z, theta), time step, run and
power-schedule phase, plus how much of each tail error the POD floor already has.

  python lin_lift_error_locations.py --compute          # ~1 min per fold and mode count
  python lin_lift_error_locations.py --analyze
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
from mf_torch.data import DataConfig, build_dataset  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--hf-modes', type=int, nargs='+', default=[32, 48])
    p.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    p.add_argument('--modes-2d', type=int, default=64)
    p.add_argument('--ridge', type=float, default=1e-10)
    p.add_argument('--lags', type=int, nargs='+', default=[0, 1, 2, 4, 8, 16, 32])
    p.add_argument('--out', default='results/lin_lift_errors_lag16h')
    p.add_argument('--compute', action='store_true')
    p.add_argument('--analyze', action='store_true')
    return p.parse_args()


def compute(a):
    os.makedirs(a.out, exist_ok=True)
    for fold in a.folds:
        for hf in a.hf_modes:
            f = os.path.join(a.out, f'err_hf{hf}_fold{fold}.npz')
            lift_cfg = np.array([a.modes_2d, a.ridge] + list(a.lags), dtype=float)
            if os.path.exists(f):
                with np.load(f) as old:
                    if 'lift_cfg' not in old:
                        print(f'[warn] {f}: no lift settings stored (older file); reusing it as is')
                    elif not np.array_equal(old['lift_cfg'], lift_cfg):
                        raise SystemExit(f'{f} was computed with other lift settings: use another --out')
                continue
            t0 = time.time()
            ds = build_dataset(DataConfig(split_mode='cv', cv_folds=5, cv_fold=fold, n_pod_3d=hf,
                                          n_pod_2d=a.modes_2d, n_pod_large=max(64, hf, a.modes_2d),
                                          lin_lift_2d_modes=a.modes_2d, lin_lift_ridge=a.ridge,
                                          lin_lift_lags=tuple(a.lags)), verbose=False)
            T = ds.T_3d['test']
            pred = ds.reconstruct(ds.raw['test']['lf_lin_pod'])
            floor = ds.reconstruct(ds.raw['test']['hf_pod'])
            pidx = [ds.cfg.runs.index(r) for r in ds.runs['test']]
            np.savez_compressed(f, err=(pred - T).astype(np.float32), err_floor=(floor - T).astype(np.float32),
                                T=T.astype(np.float32), coords=ds.coords_3d, times=ds.times,
                                runs=np.array(ds.runs['test']), power=ds.raw['test']['power'][..., 0],
                                inner=ds.masks_3d['inner'], outer=ds.masks_3d['outer'], lift_cfg=lift_cfg)
            print(f'[fold {fold}, {hf} HF modes] {time.time() - t0:.0f} s  max|err| {np.abs(pred - T).max():.1f}',
                  flush=True)


def load(a, hf):
    parts = [np.load(os.path.join(a.out, f'err_hf{hf}_fold{f}.npz')) for f in a.folds]
    d = {k: parts[0][k] for k in ('coords', 'times', 'inner', 'outer')}
    d['err'] = np.concatenate([p['err'] for p in parts], axis=2)
    d['err_floor'] = np.concatenate([p['err_floor'] for p in parts], axis=2)
    d['T'] = np.concatenate([p['T'] for p in parts], axis=2)
    d['runs'] = np.concatenate([p['runs'] for p in parts])
    d['power'] = np.concatenate([p['power'] for p in parts], axis=0)   # (R, T)
    return d


def regions(d):
    x, y, z = d['coords'].T
    rho = np.hypot(x, y)
    reg = np.full(len(x), 'wall', dtype=object)
    reg[d['outer']] = 'outer crucible'
    reg[d['inner']] = 'inner crucible'
    # finer: crucible surface (within 3 cm of its side, top or bottom) vs interior. The 3 cm
    # thresholds coincide with a layer of COMSOL mesh nodes (hundreds within a few ulps), so
    # compare with a tolerance: nodes on that layer always count as surface, on any machine.
    eps, tol = 0.03, 1e-6
    zc = np.abs(z - 0.6)
    r_in, r_out = rho, np.hypot(x - 0.44, y)
    sub = reg.copy()
    surf_in = d['inner'] & ((r_in >= 0.2 - eps - tol) | (zc >= 0.5 - eps - tol))
    surf_out = d['outer'] & ((r_out >= 0.2 - eps - tol) | (zc >= 0.5 - eps - tol))
    sub[surf_in] = 'inner crucible, surface'
    sub[d['inner'] & ~surf_in] = 'inner crucible, interior'
    sub[surf_out] = 'outer crucible, surface'
    sub[d['outer'] & ~surf_out] = 'outer crucible, interior'
    wall = reg == 'wall'
    sub[wall & (zc < 0.6 - 0.02)] = 'wall, side'
    sub[wall & (z <= 0.6) & (zc >= 0.6 - 0.02)] = 'wall, bottom'
    sub[wall & (z > 0.6) & (zc >= 0.6 - 0.02)] = 'wall, top'
    return reg, sub, rho, z, np.degrees(np.arctan2(y, x))


def analyze(a):
    out = []
    pr = lambda *s: (print(*s), out.append(' '.join(str(x) for x in s)))
    pd.set_option('display.width', 220)
    for hf in a.hf_modes:
        d = load(a, hf)
        e, ef = np.abs(d['err']), np.abs(d['err_floor'])
        N, nT, R = e.shape
        reg, sub, rho, z, th = regions(d)
        t = d['times']
        pr(f'\n================  {hf} HF modes: {R} test runs, {N} nodes, {nT} steps  ================')
        pr(f'MAE {e.mean():.3f}  p99 {np.percentile(e, 99):.2f}  p99.9 {np.percentile(e, 99.9):.2f}  max {e.max():.1f} °C'
           f'   | POD floor MAE {ef.mean():.3f} max {ef.max():.1f}')
        thr99, thr999 = np.percentile(e, 99), np.percentile(e, 99.9)

        # --- top single-point errors ---------------------------------------------------
        flat = np.argsort(e.ravel())[::-1][:25]
        n_i, t_i, r_i = np.unravel_index(flat, e.shape)
        top = pd.DataFrame(dict(run=d['runs'][r_i], t_h=t[t_i], node=n_i, region=sub[n_i],
                                rho=rho[n_i].round(3), z=z[n_i].round(3), theta=th[n_i].round(1),
                                T_true=d['T'][n_i, t_i, r_i].round(0), err=d['err'][n_i, t_i, r_i].round(1),
                                floor_err=d['err_floor'][n_i, t_i, r_i].round(1),
                                P_kW=d['power'][r_i, t_i].round(0),
                                dP_kW=(d['power'][r_i, t_i] - d['power'][r_i, np.maximum(t_i - 1, 0)]).round(0)))
        pr('\nTop 25 pointwise errors (err = pred - true; dP = power change from previous step):')
        pr(top.to_string(index=False))

        # --- by region ---------------------------------------------------------------
        rows = []
        for name in sorted(set(sub)):
            m = sub == name
            em = e[m]
            rows.append(dict(region=name, nodes=m.sum(), mae=em.mean(), floor_mae=ef[m].mean(),
                             p99=np.percentile(em, 99), max=em.max(),
                             share_of_top1pct=(em > thr99).sum() / (e > thr99).sum(),
                             share_of_top01pct=(em > thr999).sum() / (e > thr999).sum(),
                             share_of_nodes=m.mean()))
        pr('\nBy region (share_* = fraction of all points above the global p99 / p99.9 that fall in the region):')
        pr(pd.DataFrame(rows).round(3).to_string(index=False))

        # --- worst nodes ---------------------------------------------------------------
        node_p99 = np.percentile(e.reshape(N, -1), 99, axis=1)
        node_max = e.reshape(N, -1).max(1)
        wn = np.argsort(node_p99)[::-1][:15]
        pr('\n15 nodes with the highest per-node p99 error (over all test runs and steps):')
        pr(pd.DataFrame(dict(node=wn, region=sub[wn], rho=rho[wn].round(3), z=z[wn].round(3), theta=th[wn].round(1),
                             mae=e[wn].mean((1, 2)).round(2), p99=node_p99[wn].round(2), max=node_max[wn].round(1),
                             floor_p99=np.percentile(ef[wn].reshape(len(wn), -1), 99, axis=1).round(2))).to_string(index=False))

        # --- by time -----------------------------------------------------------------
        bt = pd.DataFrame(dict(t_h=t, mae=e.mean((0, 2)), p99=np.percentile(e.transpose(1, 0, 2).reshape(nT, -1), 99, axis=1),
                               max=e.max((0, 2)), share_top01=(e > thr999).sum((0, 2)) / (e > thr999).sum()))
        pr('\nBy time step (pooled over runs and nodes), steps sorted by share of top-0.1 % points, top 12:')
        pr(bt.sort_values('share_top01', ascending=False).head(12).round(3).to_string(index=False))
        lag_h = max(a.lags) * (t[1] - t[0])                # edge-padded lag window at the start of a run
        early = t < lag_h
        pr(f'First {lag_h:g} h (lag window filled with repeats): {early.mean():.0%} of steps, '
           f'{(e[:, early] > thr999).sum() / (e > thr999).sum():.0%} of top-0.1 % points')

        # --- relation to power steps ---------------------------------------------------
        P = d['power']                                     # (R, T)
        dP = np.abs(np.diff(P, axis=1, prepend=P[:, :1]))  # change into step t
        # steps since last power change (> 1 kW); the run start (heating switched on) counts as one
        since = np.zeros_like(P)
        for r in range(R):
            c = 0
            for k in range(nT):
                c = 0 if (k == 0 or dP[r, k] > 1) else c + 1
                since[r, k] = c
        cats = pd.cut(since.ravel(), [-1, 0, 1, 2, 4, 8, 1000], labels=['0 (step now)', '1', '2', '3-4', '5-8', '>8'])
        mx = e.max(0).T.ravel()   # (R*T,) worst node per run-step, ordered like P.ravel()
        mean_rt = e.mean(0).T.ravel()
        top_rt = (e > thr999).sum(0).T.ravel()
        g = pd.DataFrame(dict(since=cats, worst_node=mx, mae=mean_rt, n_top01=top_rt)).groupby('since', observed=True).agg(
            run_steps=('mae', 'size'), mae=('mae', 'mean'), mean_worst_node=('worst_node', 'mean'),
            share_top01=('n_top01', 'sum'))
        g['share_top01'] /= top_rt.sum()
        pr('\nBy steps since the last power change (0.5 h each):')
        pr(g.round(3).to_string())

        # --- by run --------------------------------------------------------------------
        br = pd.DataFrame(dict(run=d['runs'], mae=e.mean((0, 1)), p99=[np.percentile(e[:, :, r], 99) for r in range(R)],
                               max=e.max((0, 1)), share_top01=(e > thr999).sum((0, 1)) / (e > thr999).sum(),
                               floor_max=ef.max((0, 1))))
        br['regular'] = [int(r[2:]) <= 15 for r in br.run]
        pr('\nRuns sorted by share of top-0.1 % points (top 10):')
        pr(br.sort_values('share_top01', ascending=False).head(10).round(3).to_string(index=False))
        pr(f'Regular runs (pw1-15): {br.regular.mean():.0%} of runs, '
           f'{br[br.regular].share_top01.sum():.0%} of top-0.1 % points')

        # --- sign and floor share -------------------------------------------------------
        m = e > thr999
        pr(f'\nTop-0.1 % points: {np.mean(d["err"][m] > 0):.0%} over-predicted; '
           f'POD floor error there averages {ef[m].mean():.2f} °C vs lift {e[m].mean():.2f} °C '
           f'(floor explains {np.mean(ef[m] / e[m]):.0%} on average)')

        # --- figures ---------------------------------------------------------------------
        try:
            import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
            fig, ax = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
            for k, (val, lab) in enumerate([(e.mean((1, 2)), 'MAE per node'), (node_p99, 'p99 per node'), (node_max, 'max per node')]):
                o = np.argsort(val)
                sc = ax[k].scatter(rho[o], z[o], c=val[o], s=6, cmap='magma')
                ax[k].set_title(f'{lab} (°C), {hf} HF modes'); ax[k].set_xlabel('ρ (m)'); ax[k].set_ylabel('z (m)')
                ax[k].set_aspect('equal'); plt.colorbar(sc, ax=ax[k])
            fig.savefig(os.path.join(a.out, f'node_error_rho_z_hf{hf}.png'), dpi=130); plt.close(fig)
            fig, ax = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
            ax[0].plot(t, bt.mae, label='MAE'); ax[0].plot(t, bt.p99, label='p99'); ax[0].plot(t, bt['max'], label='max')
            ax[0].set_yscale('log'); ax[0].set_xlabel('t (h)'); ax[0].set_ylabel('°C'); ax[0].legend(); ax[0].set_title('Error over time, all test runs')
            ax[1].bar(g.index.astype(str), g.share_top01); ax[1].set_xlabel('steps since last power change')
            ax[1].set_ylabel('share of top-0.1 % points'); ax[1].set_title('Tail errors vs power changes')
            fig.savefig(os.path.join(a.out, f'time_error_hf{hf}.png'), dpi=130); plt.close(fig)
        except Exception as ex:
            pr('figure failed:', ex)
    with open(os.path.join(a.out, 'report.txt'), 'w') as f:
        f.write('\n'.join(out))


if __name__ == '__main__':
    a = parse_args()
    if a.compute:
        compute(a)
    if a.analyze:
        analyze(a)
