#!/usr/bin/env python
"""
train_mf_compare.py -- architecture-only comparison of multi-fidelity surrogates.

Trains, for every ensemble member (seed), on the SAME data (mf_torch.data),
with the SAME trainer (mf_torch.training.fit: loss, L2, optimiser, early
stopping, init) and the SAME seed:

  baseline     MF-POD LSTM from the original MF-POD code (MultiFidelityNN)
  progressive  progressive multi-fidelity network, Conti et al. CMAME 2026
               (levels trained sequentially, previous levels frozen)

Progressive presets (--progressive):
  furnace   L0 net_energy (dense) -> L1 lf2d_pod (lstm) -> L2 pyro (lstm)
            (ordered by when the inputs become available)
  aligned   L0 time (dense) -> L1 lf_on_hf_pod (lstm)
            (exactly the baseline's inputs: at level 1 only the architecture differs)
  or a custom spec: --levels "time:dense,lf_on_hf_pod:lstm,pyro:lstm"

Examples
  # quick smoke test
  python train_mf_compare.py --runs pw1 pw2 pw3 pw4 pw10 --split-mode explicit \
      --train-runs pw1 pw2 pw3 --val-runs pw4 --test-runs pw10 --members 1 --epochs 30

  # full comparison, trained on the regular runs + pw17
  python train_mf_compare.py --split-mode progressive_plus_one --members 10 --progressive furnace

The --firedrake-* options read the fields from .npz files of another solver instead of the COMSOL data. They were not
used for the paper, and those files are not part of this repository.

Outputs under <out>/run_<ID>/ : config.json, status.json, checkpoints/*.pt,
results.pkl (predictions, histories, bases, ...), metrics.json.
Re-running with --resume <ID> skips every (member, model) already checkpointed.
"""
import argparse
import json
import os
import pickle
import sys
import time
import traceback
from datetime import datetime

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path[:0] = [_ROOT, _HERE]
os.chdir(_ROOT)   # relative paths (data/, results/, --out) are from the repository root
from mf_torch.data import DataConfig, build_dataset                  # noqa: E402
from mf_torch.training import TrainConfig, fit, predict, count_params, resolve_device  # noqa: E402
from mf_torch.models import ProgressiveMFNetwork, MFPODLSTM          # noqa: E402

PRESETS = {
    'furnace': 'net_energy:dense,lf2d_pod:lstm,pyro:lstm',
    'aligned': 'time:dense,lf_on_hf_pod:lstm',
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group('data')
    g.add_argument('--runs', nargs='+', default=[f'pw{i}' for i in range(1, 36)])
    g.add_argument('--split-mode', default='progressive_plus_one',
                   choices=['pooled', 'progressive', 'progressive_plus_one', 'explicit', 'cv'])
    g.add_argument('--plus-one-run', default='pw17')
    g.add_argument('--cv-folds', type=int, default=5, help="split-mode cv: number of run-level folds")
    g.add_argument('--cv-fold', type=int, default=0, help="split-mode cv: test fold (0 .. cv-folds-1)")
    g.add_argument('--val-size', type=float, default=0.2,
                   help="split-mode cv / pooled: fraction of the non-test runs used for validation")
    g.add_argument('--tag', default=None,
                   help="free-text label stored in config.json; aggregate_cv.py groups cross-validation folds by it")
    g.add_argument('--train-runs', nargs='*'); g.add_argument('--val-runs', nargs='*')
    g.add_argument('--test-runs', nargs='*')
    g.add_argument('--firedrake-2d', action='store_true', help='LF (2D) from Firedrake npz')
    g.add_argument('--firedrake-3d', action='store_true', help='HF (3D) from Firedrake npz')
    g.add_argument('--firedrake-suffix', default='_30h_dt15')
    g.add_argument('--n-pod-3d', type=int, default=16)
    g.add_argument('--n-pod-2d', type=int, default=9)
    g.add_argument('--seq-length', type=int, default=10,
                   help='training window length in time steps; 0 = the whole run (one window per run)')
    g.add_argument('--window-weighting', choices=['none', 'coverage'], default='none',
                   help="loss weight per window element: 'none' = equal (with overlapping windows the first "
                        "and last seq-length-1 steps of a run are under-weighted); 'coverage' = 1/(number of "
                        "windows containing the step), so every step of a run carries the same total weight")
    g.add_argument('--noisy-pyro', action='store_true')
    g.add_argument('--target', choices=['hf', 'hf_minus_lf', 'hf_minus_lin'], default='hf',
                   help="'hf_minus_lf' = MF_POD's predict_diff; 'hf_minus_lin' = residual after the "
                        "linear lift (input modality lf_lin_pod); applied to BOTH methods")
    g.add_argument('--lin-lift-crossfit', type=int, default=0,
                   help='out-of-fold lift on the training runs: K groups, -1 = leave-one-run-out, 0 = off '
                        '(in-sample lift, so the hf_minus_lin training residual is too small)')

    g.add_argument('--lin-lift-lags', type=int, nargs='+', default=[0, 1, 2, 4, 8])
    g.add_argument('--lin-lift-ridge', type=float, default=1e-6)
    g.add_argument('--lin-lift-2d-modes', type=int, default=0,
                   help='> 0 also builds lf2d_lift (the 2D field on its own POD basis), usable as an input/level')

    g = p.add_argument_group('shared training')
    g.add_argument('--members', type=int, default=10, help='ensemble size (independent seeds)')
    g.add_argument('--seed', type=int, default=7)
    g.add_argument('--epochs', type=int, default=2000)
    g.add_argument('--patience', type=int, default=100)
    g.add_argument('--min-epochs', type=int, default=0,
                   help='early stopping cannot trigger before this epoch (guards against '
                        'a level stopping on an early plateau)')
    g.add_argument('--lr', type=float, default=1e-3)
    g.add_argument('--l2', type=float, default=1e-6)
    g.add_argument('--batch-size', type=int, default=None, help='default: full batch')
    g.add_argument('--clipnorm', type=float, default=1.0)
    g.add_argument('--amsgrad', action='store_true',
                   help='AMSGrad variant of Adam, as in the original Keras MF-POD code '
                        '(github.com/ContiPaolo/MultiFidelity_POD); applies to all trained models')
    g.add_argument('--device', default='cpu', help="cpu | cuda | mps | auto (cuda if available)")
    g.add_argument('--allow-tf32', action='store_true',
                   help='allow TF32 in cuDNN/matmul on Ampere+ GPUs (faster, ~1e-3 relative precision); '
                        'off by default so CPU and GPU runs compute in full float32')
    g.add_argument('--time-shift-eval', type=float, nargs='*', default=[-3.0, -1.0, 1.0, 3.0],
                   help='diagnostic: re-evaluate every model that takes `time` with the time input '
                        'shifted by these many hours (tests how much the model leans on absolute time)')
    g.add_argument('--restart-eval', type=int, nargs='*', default=[10, 20, 30],
                   help='diagnostic: re-evaluate every model on the test runs as if each run began at these '
                        'time steps with no history (LSTM state reset, linear-lift lags edge-padded from the '
                        'restart step), i.e. from a non-uniform starting field; done with the cumulative '
                        'signals (time, net energy) kept and re-zeroed at the restart')
    g.add_argument('--log-every', type=int, default=50)

    g = p.add_argument_group('methods')
    g.add_argument('--methods', nargs='+', default=['baseline', 'progressive'],
                   choices=['baseline', 'progressive'])
    g.add_argument('--progressive', default='furnace', choices=sorted(PRESETS))
    g.add_argument('--levels', default=None, help='custom "modality:encoder,..." (overrides --progressive)')
    g.add_argument('--latent-dim', type=int, default=4)
    g.add_argument('--enc-hidden', type=int, nargs='+', default=[32])
    g.add_argument('--dec-hidden', type=int, nargs='+', default=[32, 32])
    g.add_argument('--latent-rescale', action='store_true', help='RescaleLayer on earlier latents, as in the published code (not in the paper)')
    g.add_argument('--freeze', choices=['all', 'encoders'], default='all',
                   help="'all' = full freezing, as in the paper; 'encoders' = partial freezing, as in the authors' "
                        "published code "
                        "(only earlier encoders frozen, earlier decoders keep training). "
                        "For the published-code behaviour use together with --latent-rescale.")
    g.add_argument('--baseline-inputs', default='time,lf_on_hf_pod')
    g.add_argument('--baseline-lay', type=int, default=2)
    g.add_argument('--baseline-nodes', type=int, default=64)
    g.add_argument('--baseline-lay-dense', type=int, default=1)
    g.add_argument('--baseline-nodes-dense', type=int, default=32)
    g.add_argument('--baseline-dropout', type=float, default=0.2)

    g = p.add_argument_group('output')
    g.add_argument('--out', default='results/mf_compare')
    g.add_argument('--resume', default=None, help='run ID to continue')
    return p.parse_args()


# --------------------------------------------------------------------------
def field_metrics(ds, coeffs, split='test', start=0):
    """coeffs: unscaled HF POD coefficients (N_runs, T - start, p), compared with the
    reference from time step `start` on (start > 0: restart evaluation, or the
    full-history prediction restricted to the same steps)."""
    ref_c = ds.raw[split]['hf_pod'][:, start:]
    T_ref = ds.T_3d[split][:, start:]            # (nodes, T, runs)
    if coeffs.shape[1] != ref_c.shape[1]:
        coeffs = coeffs[:, start:]
    T_hat = ds.reconstruct(coeffs)
    err = T_hat - T_ref
    inner = ds.masks_3d['inner']
    rel_t = np.linalg.norm(err, axis=0) / np.linalg.norm(T_ref, axis=0)   # (T, runs)
    return {
        'coef_rel_err_pct': float(100 * np.mean(np.linalg.norm(coeffs - ref_c, axis=(1, 2))
                                                / np.linalg.norm(ref_c, axis=(1, 2)))),
        'field_rel_err_pct_mean_t': float(100 * rel_t.mean()),
        'mae_C': float(np.abs(err).mean()),
        'rmse_C': float(np.sqrt((err ** 2).mean())),
        'max_abs_C': float(np.abs(err).max()),
        'mae_inner_C': float(np.abs(err[inner]).mean()) if inner.any() else None,
        'mae_per_run_C': {r: float(np.abs(err[:, :, i]).mean()) for i, r in enumerate(ds.runs[split])},
        'rmse_per_run_C': {r: float(np.sqrt((err[:, :, i] ** 2).mean())) for i, r in enumerate(ds.runs[split])},
        # over nodes and runs, one value per time step (index 0 = step `start`)
        'mae_per_step_C': np.abs(err).mean(axis=(0, 2)).tolist(),
        'rmse_per_step_C': np.sqrt((err ** 2).mean(axis=(0, 2))).tolist(),
    }


def restart_key(start, rezero):
    return f'{start}' + ('_rezero' if rezero else '')


def main():
    a = parse_args()
    a.device = resolve_device(a.device)
    if a.device.startswith('cuda'):
        torch.backends.cudnn.allow_tf32 = a.allow_tf32     # PyTorch default is True for cuDNN
        torch.backends.cuda.matmul.allow_tf32 = a.allow_tf32
    print(f'Device: {a.device}' + (f' (TF32 {"on" if a.allow_tf32 else "off"})'
                                   if a.device.startswith('cuda') else ''))
    dcfg = DataConfig(runs=a.runs, use_firedrake_2d=a.firedrake_2d, use_firedrake_3d=a.firedrake_3d,
                      firedrake_suffix=a.firedrake_suffix, n_pod_3d=a.n_pod_3d, n_pod_2d=a.n_pod_2d,
                      split_mode=a.split_mode, plus_one_run=a.plus_one_run,
                      cv_folds=a.cv_folds, cv_fold=a.cv_fold, val_size=a.val_size,
                      train_runs=a.train_runs, val_runs=a.val_runs, test_runs=a.test_runs,
                      seed=a.seed, noisy_pyro=a.noisy_pyro, seq_length=a.seq_length,
                      window_weighting=a.window_weighting, lin_lift_crossfit=a.lin_lift_crossfit,
                      lin_lift_lags=tuple(a.lin_lift_lags), lin_lift_ridge=a.lin_lift_ridge,
                      lin_lift_2d_modes=a.lin_lift_2d_modes, n_pod_large=max(64, a.n_pod_3d, a.lin_lift_2d_modes))
    tcfg = TrainConfig(epochs=a.epochs, patience=a.patience, min_epochs=a.min_epochs, lr=a.lr, l2=a.l2,
                       batch_size=a.batch_size, clipnorm=a.clipnorm, amsgrad=a.amsgrad,
                       log_every=a.log_every,
                       device=a.device)
    level_spec = [tuple(s.split(':')) for s in (a.levels or PRESETS[a.progressive]).split(',')]
    base_inputs = a.baseline_inputs.split(',')
    base_params = dict(lay=a.baseline_lay, nodes=a.baseline_nodes, lay_dense=a.baseline_lay_dense,
                       nodes_dense=a.baseline_nodes_dense, dropout=a.baseline_dropout)

    # ---- run dir / config ---------------------------------------------------
    if a.resume:
        run_id = a.resume
    else:
        # timestamp, plus tag / fold so runs launched in parallel get distinct, readable folders;
        # makedirs(exist_ok=False) claims the folder atomically, a counter resolves any clash
        base = datetime.now().strftime('%Y%m%d_%H%M%S')
        if a.tag:
            base += f'_{a.tag}' + (f'_f{a.cv_fold}' if a.split_mode == 'cv' else '')
        run_id, i = base, 1
        os.makedirs(a.out, exist_ok=True)
        while True:
            try:
                os.makedirs(os.path.join(a.out, f'run_{run_id}'))
                break
            except FileExistsError:
                run_id, i = f'{base}_{i}', i + 1
    run_dir = os.path.join(a.out, f'run_{run_id}')
    ck_dir = os.path.join(run_dir, 'checkpoints')
    os.makedirs(ck_dir, exist_ok=True)
    config = dict(run_id=run_id, torch_version=torch.__version__, args=vars(a),
                  data=dcfg.to_dict(), train=tcfg.to_dict(), progressive_levels=level_spec,
                  baseline_inputs=base_inputs, baseline_params=base_params)
    cfg_path = os.path.join(run_dir, 'config.json')
    if a.resume and os.path.exists(cfg_path):
        old = json.load(open(cfg_path))
        for k in ('data', 'train', 'progressive_levels', 'baseline_inputs', 'baseline_params'):
            o, n = dict(old[k]) if isinstance(old[k], dict) else old[k], config[k]
            if k == 'train':
                o = {x: y for x, y in o.items() if x not in ('log_every', 'device')}
                n = {x: y for x, y in n.items() if x not in ('log_every', 'device')}
            if json.dumps(o, default=str) != json.dumps(n, default=str):
                print(f'[warn] --resume: {k} differs from the original run config')
    json.dump(config, open(cfg_path, 'w'), indent=2, default=str)
    status_path = os.path.join(run_dir, 'status.json')

    def status(**kw):
        kw['updated_at'] = datetime.now().isoformat(timespec='seconds')
        tmp = status_path + '.tmp'
        json.dump(kw, open(tmp, 'w'), indent=2, default=str)
        os.replace(tmp, status_path)

    # ---- data ------------------------------------------------------------------
    print('Building dataset ...')
    ds = build_dataset(dcfg)
    tgt = a.target
    has_val = len(ds.runs['val']) > 0
    splits_pred = ['val', 'test'] if has_val else ['test']
    for m, _ in level_spec:
        assert m in ds.raw['train'], f'unknown modality {m!r}'
    y_win_cache = {}

    def train_windows(names):
        key = tuple(names)
        if key not in y_win_cache:
            y_win_cache[key] = ds.windows(names, tgt)
        return y_win_cache[key]

    w_win = ds.window_weights()          # None unless --window-weighting coverage
    n_win = len(ds.windows(['hf_pod'], 'hf')[1])
    print(f'Training windows: {n_win} of length {a.seq_length if a.seq_length > 0 else len(ds.times)} '
          f'(weighting: {a.window_weighting})')
    restart_raw = {restart_key(st, rz): ds.restart_raw('test', st, rz)
                   for st in (a.restart_eval or []) for rz in (False, True)}

    def val_data(names):
        return (ds.inputs('val', names), ds.target('val', tgt)) if has_val else (None, None)

    d_out = ds.dim('hf_pod')
    preds = {}          # model name -> split -> list over members of unscaled coeffs
    histories = {}      # model name -> list over members
    t_start = time.time()

    raw_test_out = {}   # (model name, member) -> scaled test output, for the frozen-level check

    preds_shift = {}    # model name -> shift (h) -> list over members of unscaled test coeffs
    preds_restart = {}  # model name -> restart key -> list over members of unscaled test coeffs
    param_counts = {}   # model name -> (trainable, total)

    def record(name, member, net, names, hist):
        param_counts[name] = count_params(net)
        if 'time' in names and a.time_shift_eval:
            ti = names.index('time')
            for sh in a.time_shift_eval:
                xs = ds.inputs('test', names)
                xs[ti] = ((ds.raw['test']['time'] + sh) / ds.scales['time']).astype(np.float32)
                out = predict(net, xs, device=a.device)
                preds_shift.setdefault(name, {}).setdefault(sh, [None] * a.members)[member] = \
                    ds.to_hf_coeffs('test', out, tgt)
        for key, raw in restart_raw.items():
            out = predict(net, ds.restart_inputs(raw, names), device=a.device)
            preds_restart.setdefault(name, {}).setdefault(key, [None] * a.members)[member] = \
                ds.restart_to_hf_coeffs(raw, out, tgt)
        for s in splits_pred:
            out = predict(net, ds.inputs(s, names), device=a.device)
            if s == 'test':
                raw_test_out[(name, member)] = out
            preds.setdefault(name, {}).setdefault(s, [None] * a.members)[member] = ds.to_hf_coeffs(s, out, tgt)
        histories.setdefault(name, [None] * a.members)[member] = hist

    def _check_frozen(net, member, names, level_snapshots):
        # frozen-level sanity check.
        # (1) exact: every level's weights are bit-identical to right after it was trained.
        # (2) numerical: its prediction (compared in the scaled space the network works in)
        #     is unchanged up to float32 round-off -- BLAS/LSTM kernels can take a different
        #     code path once parameters no longer require grad, so bitwise equality of the
        #     outputs is not guaranteed (seen on macOS/Accelerate, and on CUDA where cuDNN
        #     picks different LSTM algorithms). (1) is what proves freezing, so it is the
        #     hard check; (2) only warns.
        max_diffs = []
        for l in range(len(level_spec)):
            for k, v in net.levels[l].state_dict().items():
                assert torch.equal(v, level_snapshots[l][k]), \
                    f'level {l} weights ({k}) changed after training later levels'
            out = predict(net, ds.inputs('test', names[:l + 1]), device=a.device)
            ref = raw_test_out[(f'progressive_L{l}', member)]
            dmax = float(np.max(np.abs(out - ref)))
            max_diffs.append(dmax)
            if not np.allclose(out, ref, rtol=1e-3, atol=1e-3):
                print(f'  [warn] level {l}: weights identical but outputs differ by up to '
                      f'{dmax:.2e} (scaled units) -- larger than expected round-off')
        print(f'  frozen-level check passed: weights identical; output round-off '
              f'max |diff| = {max(max_diffs):.1e} (scaled units)')

    def _rename(old, new, member):
        """Move one member's recorded entries from model name `old` to `new`."""
        for store in (preds, preds_shift, preds_restart):
            if old in store:
                for key, lst in store[old].items():
                    store.setdefault(new, {}).setdefault(key, [None] * a.members)[member] = lst[member]
        if (old, member) in raw_test_out:
            raw_test_out[(new, member)] = raw_test_out[(old, member)]
        if old in histories:
            histories.setdefault(new, [None] * a.members)[member] = histories[old][member]
        if old in param_counts:
            param_counts[new] = param_counts[old]

    def _report_tf_mode(net, member, names, level_snapshots):
        """freeze='encoders': earlier encoders must be unchanged; earlier decoders are
        expected to have moved. Each level's prediction is re-evaluated with the FINAL
        network (what you get at deployment, as the TF script recorded it); the
        prediction at the moment each level finished training is kept as <name>_astrained."""
        for l in range(len(names)):
            snap = level_snapshots[l]
            for k, v in net.levels[l].encoder.state_dict().items():
                assert torch.equal(v, snap['encoder.' + k]), f'level {l} encoder ({k}) changed'
            dec_now = net.levels[l].decoder.state_dict()
            num = sum(float((dec_now[k] - snap['decoder.' + k]).float().pow(2).sum()) for k in dec_now)
            den = sum(float(snap['decoder.' + k].float().pow(2).sum()) for k in dec_now)
            print(f'  level {l}: encoder unchanged; decoder changed by {100 * (num / den) ** 0.5:.0f} % '
                  f'(relative) after training later levels')
        for l in range(len(names)):
            tag = f'progressive_L{l}'
            _rename(tag, tag + '_astrained', member)
            record(tag, member, net, list(names[:l + 1]), histories[tag + '_astrained'][member])
            param_counts[tag] = param_counts[tag + '_astrained']

    for member in range(a.members):
        seed = a.seed + member
        print(f"\n{'=' * 60}\nMember {member + 1}/{a.members}  seed={seed}  "
              f"(elapsed {time.time() - t_start:.0f}s)\n{'=' * 60}")

        def logger(tag):
            def f(d):
                print(f"  [{tag}] ep {d['epoch']:5d}  loss={d['loss']:.3e}  mse={d['mse']:.3e}  "
                      f"val={d['val_mse']:.3e}  best@{d['best_epoch']}  ({d['epochs_per_sec']:.1f} ep/s)",
                      flush=True)
                status(member=member, model=tag, **d)
            return f

        # ---- baseline --------------------------------------------------------
        if 'baseline' in a.methods:
            ck = os.path.join(ck_dir, f'baseline_m{member}.pt')
            torch.manual_seed(seed); np.random.seed(seed)
            net = MFPODLSTM(base_params, sum(ds.dim(n) for n in base_inputs), d_out)
            if os.path.exists(ck):
                c = torch.load(ck, weights_only=False, map_location=a.device)
                net.load_state_dict(c['state_dict']); hist = c['history']
                print(f'  baseline: loaded checkpoint ({hist["epochs_run"]} epochs)')
            else:
                xw, yw = train_windows(base_inputs)
                print(f'  baseline: {count_params(net)[0]:,} trainable parameters')
                hist = fit(net, xw, yw, *val_data(base_inputs), cfg=tcfg,
                           on_log=logger('baseline'), seed=seed, w_train=w_win)
                torch.save({'state_dict': net.state_dict(), 'spec': net.spec(), 'history': hist}, ck)
                print(f'  baseline: best epoch {hist["best_epoch"]}/{hist["epochs_run"]}  '
                      f'{hist["monitored"]}={hist["best_monitor"]:.3e}')
            record('baseline', member, net, base_inputs, hist)

        # ---- progressive (levels sequentially, previous frozen) ---------------
        if 'progressive' in a.methods:
            torch.manual_seed(seed); np.random.seed(seed)
            net = ProgressiveMFNetwork(d_out, a.dec_hidden, latent_rescale=a.latent_rescale,
                                       freeze=a.freeze)
            names, level_snapshots = [], []
            for l, (mod, enc) in enumerate(level_spec):
                names.append(mod)
                net.add_level(ds.dim(mod), a.latent_dim, enc, a.enc_hidden, name=mod)
                tag = f'progressive_L{l}'
                ck = os.path.join(ck_dir, f'{tag}_m{member}.pt')
                if os.path.exists(ck):
                    c = torch.load(ck, weights_only=False, map_location=a.device)
                    if 'net_state' in c:      # full network state at the end of this level
                        net.load_state_dict(c['net_state'])
                    else:                     # older checkpoints (freeze='all' only)
                        net.levels[l].load_state_dict(c['state_dict'])
                    hist = c['history']
                    print(f'  {tag}: loaded checkpoint ({hist["epochs_run"]} epochs)')
                else:
                    xw, yw = train_windows(names)
                    tr_p, tot_p = count_params(net)
                    print(f'  {tag}: {tr_p:,} trainable parameters (network total {tot_p:,})')
                    hist = fit(net, xw, yw, *val_data(names), cfg=tcfg, on_log=logger(tag), seed=seed,
                               w_train=w_win)
                    torch.save({'state_dict': net.levels[l].state_dict(), 'net_state': net.state_dict(),
                                'spec': net.spec(), 'history': hist}, ck)
                    print(f'  {tag} ({mod}:{enc}): best epoch {hist["best_epoch"]}/{hist["epochs_run"]}  '
                          f'{hist["monitored"]}={hist["best_monitor"]:.3e}')
                level_snapshots.append({k: v.detach().clone() for k, v in net.levels[l].state_dict().items()})
                record(tag, member, net, list(names), hist)
            if a.freeze == 'all':
                _check_frozen(net, member, names, level_snapshots)
            else:
                _report_tf_mode(net, member, names, level_snapshots)

    # ---- metrics + save ---------------------------------------------------------
    metrics = {}
    for name, by_split in preds.items():
        arr = np.stack(by_split['test'])                          # (members, runs, T, p)
        metrics[name] = {'ensemble_mean': field_metrics(ds, arr.mean(0)),
                         'members': [field_metrics(ds, m) for m in arr]}
        mem = [m['mae_C'] for m in metrics[name]['members']]
        metrics[name]['member_mae_C_mean'] = float(np.mean(mem))
        metrics[name]['member_mae_C_std'] = float(np.std(mem))
        metrics[name]['params_trainable'], metrics[name]['params_total'] = param_counts.get(name, (None, None))
        if name in preds_shift:
            metrics[name]['time_shift_ens_mae_C'] = {
                str(sh): field_metrics(ds, np.stack(v).mean(0))['mae_C'] for sh, v in preds_shift[name].items()}
        if name in preds_restart:
            # restart: prediction started at step `st` with no history; same_steps: the ordinary
            # full-history prediction on the same steps st..end, so restart - same_steps is the
            # cost of not knowing the history
            metrics[name]['restart'] = {}
            for key, v in preds_restart[name].items():
                st = int(key.split('_')[0])
                r = field_metrics(ds, np.stack(v).mean(0), start=st)
                f = field_metrics(ds, arr.mean(0), start=st)
                metrics[name]['restart'][key] = {
                    'start_step': st, 'rezero': key.endswith('_rezero'),
                    'mae_C': r['mae_C'], 'rmse_C': r['rmse_C'], 'max_abs_C': r['max_abs_C'],
                    'mae_per_run_C': r['mae_per_run_C'], 'mae_per_step_C': r['mae_per_step_C'],
                    'same_steps_mae_C': f['mae_C'], 'same_steps_rmse_C': f['rmse_C'],
                    'same_steps_mae_per_run_C': f['mae_per_run_C']}

    print(f"\n{'model':22s} {'ens MAE °C':>11s} {'ens RMSE °C':>12s} {'inner MAE':>10s} "
          f"{'coef rel %':>10s} {'member MAE °C':>16s}")
    for name, m in metrics.items():
        e = m['ensemble_mean']
        inner = f"{e['mae_inner_C']:10.2f}" if e['mae_inner_C'] is not None else f"{'-':>10s}"
        print(f"{name:22s} {e['mae_C']:11.2f} {e['rmse_C']:12.2f} {inner} "
              f"{e['coef_rel_err_pct']:10.2f} {m['member_mae_C_mean']:9.2f} ± {m['member_mae_C_std']:.2f}")

    print(f"\n{'model':22s} {'trainable params':>17s}   (progressive: this level only; total = all levels)")
    for name, m in metrics.items():
        print(f"{name:22s} {m['params_trainable']:17,}   total {m['params_total']:,}")
    shifted = [n for n in metrics if 'time_shift_ens_mae_C' in metrics[n]]
    if shifted:
        print(f"\nTime-shift diagnostic: ensemble MAE °C with the time input shifted by Δt hours")
        hdr = ''.join(f'{"Δt=" + format(sh, "+g"):>10s}' for sh in a.time_shift_eval)
        print(f"{'model':22s} {'Δt=0':>10s}{hdr}")
        for n in shifted:
            row = ''.join(f"{metrics[n]['time_shift_ens_mae_C'][str(sh)]:10.1f}" for sh in a.time_shift_eval)
            print(f"{n:22s} {metrics[n]['ensemble_mean']['mae_C']:10.1f}{row}")

    restarted = [n for n in metrics if metrics[n].get('restart')]
    if restarted:
        keys = list(metrics[restarted[0]]['restart'])
        print('\nRestart diagnostic: ensemble MAE °C on the test runs started at step k with no history '
              '(in brackets: full-history prediction on the same steps); "_rezero" = time / net energy reset to 0')
        print(f"{'model':22s}" + ''.join(f'{"k=" + k:>18s}' for k in keys))
        for n in restarted:
            R = metrics[n]['restart']
            print(f"{n:22s}" + ''.join(f"{R[k]['mae_C']:9.2f} ({R[k]['same_steps_mae_C']:5.2f})" for k in keys))

    # references without a network, on the same test runs (POD floor, linear lift alone, NN lift alone)
    refs = {'pod_floor': ds.raw['test']['hf_pod'], 'lin_lift_alone': ds.raw['test']['lf_lin_pod'],
            'nn_lift_alone': ds.raw['test']['lf_on_hf_pod']}
    ref_metrics = {k: field_metrics(ds, v) for k, v in refs.items()}
    for key, raw in restart_raw.items():
        st = int(key.split('_')[0])
        ref_metrics['lin_lift_alone']['restart_' + key + '_mae_C'] = \
            field_metrics(ds, raw['lf_lin_pod'], start=st)['mae_C']
    json.dump(ref_metrics, open(os.path.join(run_dir, 'reference_metrics.json'), 'w'), indent=2)

    json.dump(metrics, open(os.path.join(run_dir, 'metrics.json'), 'w'), indent=2)
    results = dict(
        run_id=run_id, config=config,
        preds={k: {s: np.stack(v) for s, v in d.items()} for k, d in preds.items()},
        preds_restart={k: {s: np.stack(v) for s, v in d.items()} for k, d in preds_restart.items()},
        histories=histories, metrics=metrics, target_mode=tgt,
        runs=ds.runs, times=ds.times, scales=ds.scales,
        hf_pod={s: ds.raw[s]['hf_pod'] for s in splits_pred},
        lf_on_hf_pod={s: ds.raw[s]['lf_on_hf_pod'] for s in splits_pred},
        T_3d_test=ds.T_3d['test'], POM_3d=ds.POM_3d, S_3d=ds.S_3d, POM_2d=ds.POM_2d, S_2d=ds.S_2d,
        coords_3d=ds.coords_3d, coords_2d=ds.coords_2d, masks_3d=ds.masks_3d,
        pyro_true_test=ds.pyro_true['test'], progressive_levels=level_spec, baseline_inputs=base_inputs,
    )
    with open(os.path.join(run_dir, 'results.pkl'), 'wb') as f:
        pickle.dump(results, f)
    status(member='done', model='done', elapsed_s=time.time() - t_start)
    print(f'\nSaved {run_dir}/results.pkl and metrics.json  (RUN_ID = {run_id})')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
