"""
mf_torch/data.py -- one data pipeline shared by every multi-fidelity method.

Both the MF-POD LSTM (the original MF-POD code) and the progressive
multi-fidelity network (Conti et al., CMAME 2026) are trained from the object
returned by `build_dataset`, so loading, filtering, splitting, POD, scaling
and windowing are identical by construction. Each method only chooses which
*modalities* (named inputs) it consumes.

Modalities (arrays shaped (N_runs, N_times, d), unscaled):
    time          time in hours                                      d = 1
    net_energy    Input Energy 3D - Cooling Energy 3D (MWh)          d = 1
    input_energy  Input Energy 3D (MWh): cumulative power, no cooling
                  term (so no 3D information beyond the schedule)    d = 1
    power         Power 3D (kW)                                      d = 1
    pyro          Pyro 3D (degC), optionally the simulated
                  unreliable pyrometer (mf_torch.comsol_io)              d = 1
    lf2d_pod      2D field on its own (train-only) 2D POD basis      d = n_pod_2d
    lf_on_hf_pod  2D field interpolated (nearest) onto the 3D nodes
                  and projected on the HF POD basis (MF-POD input)   d = n_pod_3d
    lf_lin_pod    linear lift: lf_on_hf_pod at the current and a few
                  past time steps (`lin_lift_lags`), mapped to the HF
                  coefficients by a ridge regression fitted on the
                  TRAINING runs only (see `fit_linear_lift`); with
                  `lin_lift_crossfit` the training runs get out-of-fold
                  lift predictions (`crossfit_linear_lift`)        d = n_pod_3d
Target:
    hf_pod        3D field on the (train-only) HF POD basis          d = n_pod_3d

Target modes for `MFDataset.target` / `to_hf_coeffs`:
    hf            HF coefficients directly
    hf_minus_lf   HF - lf_on_hf_pod  (MF_POD's predict_diff)
    hf_minus_lin  HF - lf_lin_pod    (residual after the linear lift)

Scaling: per-variable max-abs over the training runs (paper, App. A), i.e.
per column for the POD modalities. The residual target (HF - LF, MF_POD's
`predict_diff`) is formed in physical units and then scaled by its own
per-mode max-abs: the LF field projects strongly onto the higher HF modes
(up to ~50x their HF range), so sharing the HF scale would let a few
high modes dominate the loss.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import train_test_split
from sklearn.utils import extmath

from mf_torch.paths import DATA_DIR  # noqa: E402
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from mf_torch.comsol_io import (load_and_filter_2d, load_and_filter_3d,  # noqa: E402
                            simulate_unreliable_pyrometer_batch)

MODALITIES = ('time', 'net_energy', 'input_energy', 'power', 'pyro', 'lf2d_pod', 'lf_on_hf_pod', 'lf_lin_pod')
# signals that count from the start of a run; reset to 0 by `MFDataset.restart_raw(rezero=True)`
CUMULATIVE = ('time', 'net_energy', 'input_energy')
TARGET = 'hf_pod'
TARGET_MODES = ('hf', 'hf_minus_lf', 'hf_minus_lin')
SPLITS = ('train', 'val', 'test')


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
@dataclass
class DataConfig:
    # Runs, as canonical lower-case schedule ids ('pw1' ... 'pw35').
    runs: List[str] = field(default_factory=lambda: [f'pw{i}' for i in range(1, 36)])
    # Runs pw1..pw<n_regular> are the "regular" schedules; the rest "irregular".
    n_regular: int = 15

    # Data sources. The Firedrake options read .npz files of another solver (not used for the paper, not included)
    use_firedrake_2d: bool = False
    use_firedrake_3d: bool = False
    comsol_dir: str = DATA_DIR
    firedrake_dir: str = 'firedrake_port/model/run_logs'
    firedrake_suffix: str = '_30h_dt15'

    # Spatial filtering
    region_type: str = 'crucibles_and_wall'
    region_kwargs: Dict = field(default_factory=lambda: {'r_surface_thickness': 0.05,
                                                          'z_surface_thickness': 0.05})

    # POD
    n_pod_3d: int = 16
    n_pod_2d: int = 9
    n_pod_large: int = 64          # computed modes (randomized SVD), truncated after

    # Linear lift (modality 'lf_lin_pod'): lags in time steps of lf_on_hf_pod used as
    # regressors (0 = current step; earlier steps are edge-padded at the start of a run),
    # and the ridge penalty relative to the mean diagonal of X^T X (0 = plain least squares).
    # The default 1e-6 is NOT harmless: validation runs picked 1e-8 in every fold, which
    # lowers the lift-alone test MAE by 0.10-0.16 degC.
    # The default is kept at 1e-6 so earlier results (results/pod_sweep_l2_1e-6) stay reproducible.
    lin_lift_lags: Sequence[int] = (0, 1, 2, 4, 8)
    lin_lift_ridge: float = 1e-6
    # Extra lift regressors: the first k modes of the 2D field on its OWN 2D POD basis (lagged
    # like lf_on_hf_pod). 0 = HF-basis input only (the original lift). The HF projection of
    # the lifted 2D field discards 2D information; k = 64 recovers most of it.
    lin_lift_2d_modes: int = 0
    # Cross-fitting of the lift on the TRAINING runs. 0 = off: the lift fitted on all training runs
    # is also applied to them, so their lf_lin_pod (and the hf_minus_lin residual a network learns
    # from) is in-sample and much smaller than on unseen runs. K >= 2 = the training runs are split
    # into K groups and each group's lf_lin_pod comes from a lift fitted on the other groups;
    # -1 = leave-one-run-out. Val/test always use the lift fitted on all training runs.
    lin_lift_crossfit: int = 0
    # Scaling of the residual targets (hf_minus_lf, hf_minus_lin): 'per_mode' = each mode by its own
    # max-abs over the training runs (default; every mode weighs the same in the loss); 'shared' = one
    # common factor (the largest per-mode max-abs) for all modes, so with the orthonormal POD basis
    # the MSE loss is proportional to the field MSE in degC and the large leading modes dominate.
    residual_scale: str = 'per_mode'
    # 'lift_x_white': PCA-whitened lift_x (training rows); components with singular value below
    # lift_whiten_tol * largest are dropped. Gradient training on the raw, strongly correlated lagged
    # features stalled (method D of run_pod_sweep.py); whitening removes the ill-conditioning that least
    # squares handles exactly.
    lift_whiten_tol: float = 1e-6

    # Split
    split_mode: str = 'pooled'     # 'pooled' | 'progressive' | 'progressive_plus_one' | 'explicit' | 'cv'
    cv_folds: int = 5              # split_mode='cv': number of run-level folds
    cv_fold: int = 0               # split_mode='cv': which fold is the test set (0 .. cv_folds-1)
    plus_one_run: str = 'pw17'
    test_size: float = 0.2
    val_size: float = 0.2
    train_runs: Optional[List[str]] = None   # only for split_mode='explicit'
    val_runs: Optional[List[str]] = None
    test_runs: Optional[List[str]] = None
    seed: int = 7

    # Pyrometer
    noisy_pyro: bool = False
    pyro_kwargs: Dict = field(default_factory=dict)   # passed to simulate_unreliable_pyrometer_batch
    pyro_noise_seed: Optional[int] = None

    # Windows
    seq_length: int = 10           # training window length in time steps; <= 0 = the whole run
    seq_freq: int = 1
    # Loss weight per window element: 'none' = every element counts once, so with overlapping
    # stride-1 windows a step t is counted in min(t+1, L, ...) windows and the first/last L-1
    # steps of a run are under-weighted; 'coverage' = 1 / (number of windows containing that
    # step), so every (run, step) carries the same total weight (see `window_weights`).
    window_weighting: str = 'none'

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def resolve_run(schedule: str, use_firedrake: bool, cfg: DataConfig):
    """Canonical id ('pw10') -> (run_name, data_dir)."""
    if use_firedrake:
        return f'{schedule}{cfg.firedrake_suffix}', cfg.firedrake_dir
    return schedule.upper(), cfg.comsol_dir


def _abspath(p):
    return p if os.path.isabs(p) else os.path.join(_REPO_ROOT, p)


def load_results_csv(schedule: str, cfg: DataConfig) -> pd.DataFrame:
    fp = os.path.join(_abspath(cfg.comsol_dir), f'{schedule.upper()}_Results.csv')
    with open(fp) as f:
        for _ in range(4):
            next(f)
        header = next(f).lstrip('%').strip()
        cols = [c.strip() for c in header.split(',')]
    return pd.read_csv(fp, skiprows=5, names=cols)


def pod_basis(snapshots: np.ndarray, n_keep: int, n_compute: int):
    """Randomized SVD, same call as compute_randomized_SVD in both code bases."""
    n_compute = min(max(n_keep, n_compute), min(snapshots.shape))
    U, S, _ = extmath.randomized_svd(snapshots, n_components=n_compute, transpose=False,
                                      flip_sign=False, random_state=123)
    return U[:, :n_keep], S


def project(T: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """(N_nodes, N_times, N_runs) @ (N_nodes, p) -> (N_runs, N_times, p)."""
    return np.einsum('ijk,ip->kjp', T, basis)


def lagged_features(q: np.ndarray, lags: Sequence[int]) -> np.ndarray:
    """(N_runs, N_times, p) -> (N_runs, N_times, p * len(lags) + 1): the coefficients at
    t - lag for every lag (edge-padded with the run's first step), plus a constant 1."""
    n_runs, n_t, p = q.shape
    cols = []
    for lag in lags:
        shifted = np.concatenate([np.repeat(q[:, :1], lag, axis=1), q[:, :n_t - lag]], axis=1)
        cols.append(shifted)
    cols.append(np.ones((n_runs, n_t, 1), dtype=q.dtype))
    return np.concatenate(cols, axis=-1)


def whiten_features(x: np.ndarray, train_idx, tol: float = 1e-6):
    """PCA-whiten (N_runs, N_times, d) features on the training runs: centre, rotate onto the
    principal directions and scale each to unit variance; directions with singular value below
    tol * largest are dropped. Returns the whitened array (N_runs, N_times, k) and the transform."""
    d = x.shape[-1]
    X = x[train_idx].reshape(-1, d).astype(np.float64)
    mu = X.mean(0)
    _, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    keep = s > tol * s[0]
    W = Vt[keep].T / s[keep] * np.sqrt(max(X.shape[0] - 1, 1))      # (d, k)
    z = (x.astype(np.float64) - mu) @ W
    return z.astype(x.dtype), dict(mu=mu, W=W, n_kept=int(keep.sum()), n_dropped=int((~keep).sum()),
                                   cond_raw=float(s[0] / s[s > 0].min()))


def fit_linear_lift(lf: np.ndarray, hf: np.ndarray, lags: Sequence[int], ridge: float = 1e-3) -> Dict:
    """Ridge regression from lagged LF coefficients to HF coefficients.

    lf, hf: (N_train_runs, N_times, p) unscaled coefficients on the HF POD basis.
    Returns dict(W, x_scale, lags): HF ~ (lagged_features(lf) / x_scale) @ W.
    Regressor columns are max-abs scaled (training data) so that one ridge penalty
    is meaningful for all modes; `ridge` multiplies the mean diagonal of X^T X."""
    X = lagged_features(lf, lags)
    X = X.reshape(-1, X.shape[-1])
    Y = hf.reshape(-1, hf.shape[-1])
    x_scale = np.max(np.abs(X), axis=0)
    x_scale = np.where(x_scale == 0, 1.0, x_scale)
    Xs = X / x_scale
    G = Xs.T @ Xs
    lam = ridge * np.mean(np.diag(G))
    W = np.linalg.solve(G + lam * np.eye(G.shape[0]), Xs.T @ Y)
    return dict(W=W, x_scale=x_scale, lags=tuple(lags), ridge=ridge)


def crossfit_linear_lift(lf: np.ndarray, hf: np.ndarray, lags: Sequence[int], ridge: float,
                         n_groups: int, seed: int = 0) -> np.ndarray:
    """Out-of-fold lift predictions for the training runs: the runs are split into `n_groups`
    groups (-1 or >= N_runs = leave-one-run-out) and each group is predicted by a lift fitted on
    the remaining runs. lf, hf: (N_runs, N_times, p); returns (N_runs, N_times, p_hf)."""
    n = lf.shape[0]
    k = n if n_groups < 0 or n_groups >= n else int(n_groups)
    if k < 2:
        raise ValueError(f'cross-fitting needs at least 2 groups, got {n_groups} for {n} runs')
    group = np.random.default_rng(seed).permutation(n) % k
    out = np.empty(hf.shape, dtype=float)
    for g in range(k):
        held = group == g
        lift = fit_linear_lift(lf[~held], hf[~held], lags, ridge)
        out[held] = apply_linear_lift(lift, lf[held])
    return out


def lin_lift_inputs(raw: Dict[str, np.ndarray], lift_or_k) -> np.ndarray:
    """Lift regressors from a dict of unscaled modalities: lf_on_hf_pod, plus the first k
    modes of the 2D field on its own basis ('lf2d_lift') when k > 0. `lift_or_k` is a fitted
    lift dict (uses its 'k2d') or k itself."""
    k = lift_or_k.get('k2d', 0) if isinstance(lift_or_k, dict) else int(lift_or_k)
    if k <= 0:
        return raw['lf_on_hf_pod']
    return np.concatenate([raw['lf_on_hf_pod'], raw['lf2d_lift'][..., :k]], axis=-1)


def apply_linear_lift(lift: Dict, lf: np.ndarray) -> np.ndarray:
    """(N_runs, N_times, p) LF coefficients -> (N_runs, N_times, p) lifted coefficients."""
    X = lagged_features(lf, lift['lags']) / lift['x_scale']
    return X @ lift['W']


def sliding_windows(arrays: Sequence[np.ndarray], seq_length: int, freq: int = 1):
    """All full windows of every run (including the last one). Each array is
    (N_runs, N_times, d); returns a list of (N_windows, seq_length, d)."""
    n_runs, n_t = arrays[0].shape[:2]
    if seq_length <= 0:
        seq_length = n_t
    if seq_length > n_t:
        raise ValueError(f'seq_length {seq_length} > run length {n_t}')
    starts = list(range(0, n_t - seq_length + 1, freq))
    out = []
    for a in arrays:
        assert a.shape[:2] == (n_runs, n_t)
        out.append(np.stack([a[i, j:j + seq_length] for i in range(n_runs) for j in starts]))
    return out


def window_weights(n_runs: int, n_t: int, seq_length: int, freq: int = 1,
                   mode: str = 'coverage') -> np.ndarray:
    """Per-element loss weights for the windows of `sliding_windows`, shape
    (N_windows, seq_length), same window order (run-major). mode='coverage': the weight of
    an element at run step t is 1 / (number of windows containing t), so each (run, step)
    carries the same total weight; normalised to mean 1 so the loss keeps its scale.
    mode='none': all ones."""
    if seq_length <= 0:
        seq_length = n_t
    starts = list(range(0, n_t - seq_length + 1, freq))
    if mode == 'none':
        return np.ones((n_runs * len(starts), seq_length), dtype=np.float32)
    if mode != 'coverage':
        raise ValueError(f'unknown window weighting {mode!r}')
    cover = np.zeros(n_t)
    for j in starts:
        cover[j:j + seq_length] += 1
    w = np.stack([1.0 / cover[j:j + seq_length] for j in starts])
    w = np.tile(w, (n_runs, 1))
    return (w / w.mean()).astype(np.float32)


def _split_runs(cfg: DataConfig):
    runs = list(cfg.runs)
    idx = np.arange(len(runs))
    irregular = np.array([int(r.lower().lstrip('pw')) > cfg.n_regular for r in runs])
    rs = cfg.seed
    if cfg.split_mode == 'pooled':
        trval, te = train_test_split(idx, test_size=cfg.test_size, random_state=rs)
        tr, va = train_test_split(trval, test_size=cfg.val_size, random_state=rs)
    elif cfg.split_mode in ('progressive', 'progressive_plus_one'):
        tr = list(idx[~irregular])
        hold = list(idx[irregular])
        if cfg.split_mode == 'progressive_plus_one':
            p1 = runs.index(cfg.plus_one_run.lower())
            assert irregular[p1], f'{cfg.plus_one_run} is a regular run'
            tr.append(p1)
            hold.remove(p1)
        va, te = train_test_split(np.array(hold), test_size=0.5, random_state=rs)
        tr = np.array(tr)
    elif cfg.split_mode == 'cv':
        # Run-level K-fold cross-validation, stratified by schedule type: regular and irregular
        # runs are each shuffled (fixed by `seed`) and dealt round-robin into the folds, so every
        # run is a test run in exactly one fold and every fold mixes both schedule types.
        # Validation runs are taken from the remaining runs (fraction `val_size`, stratified).
        k, f = cfg.cv_folds, cfg.cv_fold
        if not 0 <= f < k:
            raise ValueError(f'cv_fold must be in 0..{k - 1}, got {f}')
        rng = np.random.default_rng(rs)
        fold_of = np.empty(len(runs), dtype=int)
        offset = 0
        for group in (idx[~irregular], idx[irregular]):
            g = rng.permutation(group)
            fold_of[g] = (np.arange(len(g)) + offset) % k
            offset += len(g)            # continue round-robin so fold sizes stay balanced
        te = idx[fold_of == f]
        rest = idx[fold_of != f]
        try:        # stratified when both schedule types have enough runs, otherwise plain
            tr, va = train_test_split(rest, test_size=cfg.val_size, random_state=rs,
                                      stratify=irregular[rest])
        except ValueError:
            tr, va = train_test_split(rest, test_size=cfg.val_size, random_state=rs)
    elif cfg.split_mode == 'explicit':
        pos = {r: i for i, r in enumerate(runs)}
        tr = np.array([pos[r.lower()] for r in cfg.train_runs])
        va = np.array([pos[r.lower()] for r in (cfg.val_runs or [])], dtype=int)
        te = np.array([pos[r.lower()] for r in cfg.test_runs])
        for (a, ia), (b, ib) in (((('train', tr), ('val', va))), (('train', tr), ('test', te)), (('val', va), ('test', te))):
            both = sorted(set(ia) & set(ib))
            if both:
                raise ValueError(f'explicit split: runs {[runs[i] for i in both]} are in both {a} and {b}')
    else:
        raise ValueError(f'unknown split_mode {cfg.split_mode!r}')
    return {'train': np.sort(tr), 'val': np.sort(va), 'test': np.sort(te)}


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
@dataclass
class MFDataset:
    cfg: DataConfig
    runs: Dict[str, List[str]]                 # split -> run ids
    times: np.ndarray
    raw: Dict[str, Dict[str, np.ndarray]]      # split -> name -> unscaled (N, T, d)
    scales: Dict[str, np.ndarray]              # name -> (d,)
    POM_3d: np.ndarray
    S_3d: np.ndarray
    POM_2d: np.ndarray
    S_2d: np.ndarray
    coords_3d: np.ndarray
    coords_2d: np.ndarray
    masks_3d: Dict[str, np.ndarray]
    T_3d: Dict[str, np.ndarray]                # split -> (N_nodes_3d, N_times, N_runs)
    pyro_true: Dict[str, np.ndarray]
    lin_lift: Optional[Dict] = None            # fit_linear_lift(...) on the training runs

    # residual target mode -> the LF modality it is the residual of
    RESIDUAL_BASE = {'hf_minus_lf': 'lf_on_hf_pod', 'hf_minus_lin': 'lf_lin_pod'}

    # ---- scaled access --------------------------------------------------
    def scaled(self, split: str, name: str) -> np.ndarray:
        return (self.raw[split][name] / self.scales[name]).astype(np.float32)

    def inputs(self, split: str, names: Sequence[str]) -> List[np.ndarray]:
        return [self.scaled(split, n) for n in names]

    def target(self, split: str, mode: str = 'hf') -> np.ndarray:
        """Scaled training target. mode='hf': HF coefficients;
        mode='hf_minus_lf': HF - LF-on-HF-basis (MF_POD's predict_diff);
        mode='hf_minus_lin': HF - linearly lifted LF."""
        if mode == 'hf':
            return self.scaled(split, TARGET)
        if mode in self.RESIDUAL_BASE:
            d = self.raw[split][TARGET] - self.raw[split][self.RESIDUAL_BASE[mode]]
            return (d / self.scales[mode]).astype(np.float32)
        raise ValueError(mode)

    def to_hf_coeffs(self, split: str, pred_scaled: np.ndarray, mode: str = 'hf') -> np.ndarray:
        """Model output (scaled, in `mode` space) -> unscaled HF POD coefficients."""
        if mode in self.RESIDUAL_BASE:
            return pred_scaled * self.scales[mode] + self.raw[split][self.RESIDUAL_BASE[mode]]
        if mode != 'hf':
            raise ValueError(mode)
        return pred_scaled * self.scales[TARGET]

    def reconstruct(self, coeffs: np.ndarray) -> np.ndarray:
        """(N_runs, N_times, n_pod_3d) unscaled -> (N_nodes_3d, N_times, N_runs) in degC."""
        return np.einsum('ip,kjp->ijk', self.POM_3d, coeffs)

    def windows(self, names: Sequence[str], target_mode: str = 'hf', split: str = 'train'):
        xs = self.inputs(split, names)
        out = sliding_windows(xs + [self.target(split, target_mode)],
                              self.cfg.seq_length, self.cfg.seq_freq)
        return out[:-1], out[-1]

    def window_weights(self, split: str = 'train') -> Optional[np.ndarray]:
        """Loss weights matching `windows(...)`, or None when cfg.window_weighting == 'none'."""
        if self.cfg.window_weighting == 'none':
            return None
        n_runs, n_t = self.raw[split][TARGET].shape[:2]
        return window_weights(n_runs, n_t, self.cfg.seq_length, self.cfg.seq_freq,
                              self.cfg.window_weighting)

    # ---- restart evaluation ------------------------------------------------
    def restart_raw(self, split: str, start: int, rezero: bool = False) -> Dict[str, np.ndarray]:
        """Unscaled modalities of `split` as if every run began at step `start` with no
        history: all arrays sliced from `start` on, and the linear lift re-applied so its
        lags are edge-padded with step `start` instead of using steps before it. The field
        at `start` is non-uniform, so this probes how the surrogate copes with a starting
        state it was not trained to start from. rezero=True also resets the CUMULATIVE
        signals (time, net energy) to 0 at the restart, as for a new run that starts from
        that state; rezero=False keeps their values (the energy counter then still says
        how much energy went in before the restart)."""
        n_t = self.raw[split][TARGET].shape[1]
        if not 0 <= start < n_t:
            raise ValueError(f'restart step {start} outside 0..{n_t - 1}')
        if split == 'train' and self.lin_lift and self.lin_lift.get('crossfit'):
            raise ValueError('restart_raw re-applies the full lift, which would undo cross-fitting '
                             'on the training runs')
        raw = {k: v[:, start:].copy() for k, v in self.raw[split].items()}
        if self.lin_lift is not None and 'lf_lin_pod' in raw:
            raw['lf_lin_pod'] = apply_linear_lift(self.lin_lift, lin_lift_inputs(raw, self.lin_lift))
        if rezero:
            for k in CUMULATIVE:
                if k in raw:
                    raw[k] = raw[k] - raw[k][:, :1]
        return raw

    def restart_inputs(self, raw: Dict[str, np.ndarray], names: Sequence[str]) -> List[np.ndarray]:
        """Scaled network inputs from a `restart_raw` dict (training-run scales)."""
        return [(raw[n] / self.scales[n]).astype(np.float32) for n in names]

    def restart_to_hf_coeffs(self, raw: Dict[str, np.ndarray], pred_scaled: np.ndarray,
                             mode: str = 'hf') -> np.ndarray:
        """`to_hf_coeffs` for a prediction made from `restart_inputs(raw, ...)`."""
        if mode in self.RESIDUAL_BASE:
            return pred_scaled * self.scales[mode] + raw[self.RESIDUAL_BASE[mode]]
        if mode != 'hf':
            raise ValueError(mode)
        return pred_scaled * self.scales[TARGET]

    def dim(self, name: str) -> int:
        return self.raw['train'][name].shape[-1]


def build_dataset(cfg: DataConfig, verbose: bool = True) -> MFDataset:
    log = print if verbose else (lambda *a, **k: None)
    runs = [r.lower() for r in cfg.runs]
    cfg.runs = runs

    # ---- load fields ----------------------------------------------------
    T2, T3, times_ref, c2, c3 = [], [], None, None, None
    for r in runs:
        n2, d2 = resolve_run(r, cfg.use_firedrake_2d, cfg)
        n3, d3 = resolve_run(r, cfg.use_firedrake_3d, cfg)
        c2_, T2_, t2_, _ = load_and_filter_2d(n2, region_type=cfg.region_type,
                                              data_dir=_abspath(d2), **cfg.region_kwargs)
        c3_, T3_, t3_, _ = load_and_filter_3d(n3, region_type=cfg.region_type,
                                              data_dir=_abspath(d3), **cfg.region_kwargs)
        if times_ref is None:
            times_ref, c2, c3 = t3_, c2_, c3_
        if not (len(t3_) == len(times_ref) and np.allclose(t3_, times_ref)):
            raise ValueError(f'{r}: 3D time grid differs from the first run')
        if not (len(t2_) == len(times_ref) and np.allclose(t2_, times_ref)):
            # e.g. a Firedrake 2D run saved at a different dt: resample onto the 3D grid
            log(f'  [warn] {r}: 2D time grid differs from 3D -- linearly resampling 2D')
            T2_ = np.stack([np.interp(times_ref, t2_, row) for row in T2_])
        if T2_.shape[0] != c2.shape[0] or T3_.shape[0] != c3.shape[0]:
            raise ValueError(f'{r}: node count differs from the first run')
        T2.append(T2_); T3.append(T3_)
        log(f'  {r}: 2D {n2} ({d2}) {T2_.shape} | 3D {n3} ({d3}) {T3_.shape}')
    T2 = np.stack(T2, axis=2)   # (N2, T, R)
    T3 = np.stack(T3, axis=2)   # (N3, T, R)
    times = np.asarray(times_ref, dtype=float)
    n_t = len(times)

    # ---- scalar signals (always COMSOL Results.csv) -----------------------
    R = len(runs)
    power, net_energy, input_energy, pyro_true = (np.zeros((R, n_t)) for _ in range(4))
    for i, r in enumerate(runs):
        df = load_results_csv(r, cfg)
        power[i] = df['Power 3D (kW)'].values[:n_t]
        input_energy[i] = df['Input Energy 3D (MWh)'].values[:n_t]
        net_energy[i] = (df['Input Energy 3D (MWh)'].values[:n_t]
                         - df['Cooling Energy 3D (MWh)'].values[:n_t])
        pyro_true[i] = df['Pyro 3D (°C)'].values[:n_t]
    if cfg.noisy_pyro:
        seed = cfg.pyro_noise_seed if cfg.pyro_noise_seed is not None else cfg.seed
        pyro = simulate_unreliable_pyrometer_batch(pyro_true, times, seed=seed, **cfg.pyro_kwargs)
    else:
        pyro = pyro_true

    # ---- split -------------------------------------------------------------
    split_idx = _split_runs(cfg)
    run_names = {s: [runs[i] for i in split_idx[s]] for s in SPLITS}
    for s in SPLITS:
        log(f'  {s:5s} ({len(run_names[s])}): {run_names[s]}')
    tr = split_idx['train']

    # ---- POD bases from training runs only ------------------------------------
    POM_3d, S_3d = pod_basis(T3[:, :, tr].reshape(T3.shape[0], -1, order='F'),
                             cfg.n_pod_3d, cfg.n_pod_large)
    k2d = int(cfg.lin_lift_2d_modes)
    # 2D basis computed once with enough modes for both lf2d_pod and the lift (the leading
    # modes are identical to a basis computed with n_keep = n_pod_2d)
    POM_2d_all, S_2d = pod_basis(T2[:, :, tr].reshape(T2.shape[0], -1, order='F'),
                                 max(cfg.n_pod_2d, k2d), cfg.n_pod_large)
    POM_2d = POM_2d_all[:, :cfg.n_pod_2d]

    # ---- LF interpolated onto 3D nodes (nearest neighbour in (rho, z)) ----------
    rho_z_3d = np.column_stack([np.hypot(c3[:, 0], c3[:, 1]), c3[:, 2]])
    _, nn_idx = cKDTree(c2).query(rho_z_3d)
    T2_on_3d = T2[nn_idx]       # (N3, T, R)

    # ---- modalities --------------------------------------------------------------
    full = {
        'time': np.broadcast_to(times[None, :, None], (R, n_t, 1)).copy(),
        'net_energy': net_energy[:, :, None],
        'input_energy': input_energy[:, :, None],
        'power': power[:, :, None],
        'pyro': pyro[:, :, None],
        'lf2d_pod': project(T2, POM_2d),
        'lf_on_hf_pod': project(T2_on_3d, POM_3d),
        TARGET: project(T3, POM_3d),
    }
    # ---- linear lift, fitted on the training runs only ----------------------------
    if k2d > 0:
        full['lf2d_lift'] = project(T2, POM_2d_all[:, :k2d])
    X_lift = lin_lift_inputs(full, k2d)
    lin_lift = fit_linear_lift(X_lift[tr], full[TARGET][tr], cfg.lin_lift_lags, cfg.lin_lift_ridge)
    lin_lift['k2d'] = k2d
    full['lf_lin_pod'] = apply_linear_lift(lin_lift, X_lift)
    # the lift's own regressors as a network input (methods D-F of run_pod_sweep.py): the lagged
    # lf_on_hf_pod (+ 2D own-basis modes) at the lift's lags, without the constant column
    full['lift_x'] = lagged_features(X_lift, cfg.lin_lift_lags)[..., :-1]
    full['lift_x_white'], lift_white = whiten_features(full['lift_x'], tr, cfg.lift_whiten_tol)
    lin_lift['whiten'] = lift_white
    if cfg.lin_lift_crossfit:
        full['lf_lin_pod'][tr] = crossfit_linear_lift(X_lift[tr], full[TARGET][tr], cfg.lin_lift_lags,
                                                      cfg.lin_lift_ridge, cfg.lin_lift_crossfit, cfg.seed)
        lin_lift['crossfit'] = cfg.lin_lift_crossfit
    raw ={s: {k: v[split_idx[s]] for k, v in full.items()} for s in SPLITS}

    def maxabs(a):
        m = np.max(np.abs(a.reshape(-1, a.shape[-1])), axis=0)
        return np.where(m == 0, 1.0, m)
    scales = {k: maxabs(raw['train'][k]) for k in full}
    for mode, base in MFDataset.RESIDUAL_BASE.items():
        scales[mode] = maxabs(raw['train'][TARGET] - raw['train'][base])
        if cfg.residual_scale == 'shared':
            scales[mode] = np.full_like(scales[mode], scales[mode].max())
        elif cfg.residual_scale != 'per_mode':
            raise ValueError(f'unknown residual_scale {cfg.residual_scale!r}')

    # ---- crucible masks ---------------------------------------------------------
    x, y, z = c3[:, 0], c3[:, 1], c3[:, 2]
    zc = np.abs(z - 0.6)
    eps = 1e-2
    masks = {
        'inner': (np.hypot(x, y) <= 0.2 + eps) & (zc <= 0.5 + eps),
        'outer': (np.hypot(x - 0.44, y) <= 0.2 + eps) & (zc <= 0.5 + eps),
    }

    return MFDataset(cfg=cfg, runs=run_names, times=times, raw=raw, scales=scales,
                     POM_3d=POM_3d, S_3d=S_3d, POM_2d=POM_2d, S_2d=S_2d,
                     coords_3d=c3, coords_2d=c2, masks_3d=masks,
                     T_3d={s: T3[:, :, split_idx[s]] for s in SPLITS},
                     pyro_true={s: pyro_true[split_idx[s]] for s in SPLITS},
                     lin_lift=lin_lift)
