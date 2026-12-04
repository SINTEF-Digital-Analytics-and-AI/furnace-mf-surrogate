"""Per-mode error of the MF-POD LSTM (A) vs the linear lift at 48 modes, redone on the L2 0 models of
results/pod_sweep_cv_l20 (paper §6 TODO; the first version, mode_errors.py, used the L2 1e-6 models of
results/pod_sweep_ntrain). Run from the repository root, on the machine that trained the checkpoints
(the POD basis signs depend on the BLAS build; the reload is checked against the saved by_run files).

  python experiments/mode_errors_l20.py            # writes results/mode_errors_l20_by_fold.csv
"""
import os, sys, glob
import numpy as np, pandas as pd
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path[:0] = [_ROOT, _HERE]
os.chdir(_ROOT)   # relative paths (data/, results/, --out) are from the repository root
import run_pod_sweep as R
from mf_torch.data import DataConfig, build_dataset
from mf_torch.training import TrainConfig

OUT = 'results/pod_sweep_cv_l20'
MODES, MEMBERS, SEED = 48, 5, 7
LIFT = dict(lin_lift_lags=(0, 1, 2, 4, 8, 16, 32), lin_lift_2d_modes=64, lin_lift_ridge=1e-10)   # lift_config.json
tcfg = TrainConfig(epochs=1, patience=1, device='cpu')
bands = [(0, 16), (16, 32), (32, 48)]
ref = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{OUT}/by_run_pod{MODES}_f*.csv'))])
rows = []
for fold in range(5):
    ds = build_dataset(DataConfig(split_mode='cv', cv_folds=5, cv_fold=fold, n_pod_3d=MODES, n_pod_large=64,
                                  seq_length=10, lin_lift_crossfit=0, seed=SEED, **LIFT), verbose=False)
    c = R.CONFIGS['A: NN lift, HF-LF']
    preds = []
    for m in range(MEMBERS):
        ck = f'{OUT}/checkpoints/pod{MODES}_f{fold}_A_m{m}.pt'
        if not os.path.exists(ck):
            sys.exit(f'missing {ck}: run on the machine that trained {OUT}')
        p, _ = R.train_member(ds, c['inputs'], c['target'], SEED + m, ck, tcfg, 'cpu'); preds.append(p)
    A = np.mean(preds, 0); L = ds.raw['test']['lf_lin_pod']; H = ds.raw['test']['hf_pod']; NN = ds.raw['test']['lf_on_hf_pod']
    T = ds.T_3d['test']
    saved = ref[(ref.fold == fold) & ref.model.str.startswith('A:')]['mae'].mean()
    got = np.mean([e['mae'] for e in R.run_errors(ds, A)])
    if abs(got - saved) > 0.05 * saved:
        sys.exit(f'fold {fold}: reloaded LSTM gives {got:.3f} °C, saved {saved:.3f} °C: POD basis differs from the '
                 'one the checkpoints were trained with; run where they were trained.')
    mae = lambda C: np.abs(ds.reconstruct(C) - T).mean()
    def band_rms(C, lo, hi):
        D = np.zeros_like(C); D[..., lo:hi] = (C - H)[..., lo:hi]; return np.sqrt((ds.reconstruct(D) ** 2).mean())
    def hybrid(Clo, Chi, k):
        C = Chi.copy(); C[..., :k] = Clo[..., :k]; return C
    r = dict(fold=fold, mae_A=mae(A), mae_lift=mae(L), mae_floor=mae(H),
             mae_A_low16_lift_high=mae(hybrid(A, L, 16)), mae_lift_low16_A_high=mae(hybrid(L, A, 16)),
             mae_A_low32_lift_high=mae(hybrid(A, L, 32)))
    for lo, hi in bands:
        r[f'rms_A_{lo+1}-{hi}'] = band_rms(A, lo, hi); r[f'rms_lift_{lo+1}-{hi}'] = band_rms(L, lo, hi)
        r[f'rms_NNlift_{lo+1}-{hi}'] = band_rms(NN, lo, hi)
    tot = sum(band_rms(A, lo, hi) ** 2 for lo, hi in bands)
    r['frac_A_sq_err_modes_1-16'] = band_rms(A, 0, 16) ** 2 / tot
    rows.append(r)
    print(f'fold {fold} done', {k: round(float(v), 3) for k, v in r.items() if k != 'fold'}, flush=True)
df = pd.DataFrame(rows); print(df.mean().round(3).to_string())
df.to_csv('results/mode_errors_l20_by_fold.csv', index=False)
