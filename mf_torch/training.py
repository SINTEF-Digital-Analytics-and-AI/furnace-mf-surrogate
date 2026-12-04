"""
mf_torch/training.py -- one training loop shared by every method.

Objective (Conti et al. 2026, Eqs. 4-5):
    L = MSE(y_hat, y) + lambda_reg * sum_W ||W||_2^2
where the sum runs over the weight matrices currently being optimised
(requires_grad=True, ndim >= 2 -- biases are not penalised). With
lambda_Phi = lambda_Psi = 1 as in the paper, encoder and decoder weights share
the single `l2` coefficient. The MSE is the element-wise mean (as in Keras and
in the authors' code), so the paper's lambda values keep their meaning.
NaNs in the target are masked out. Optional per-element weights (`w_train`, one per
window element, e.g. mf_torch.data.window_weights) turn the MSE into a weighted mean;
validation is always unweighted.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, asdict
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn


@dataclass
class TrainConfig:
    epochs: int = 2000
    patience: int = 100
    min_epochs: int = 0               # early stopping cannot trigger before this many epochs
    lr: float = 1e-3
    l2: float = 1e-6                 # lambda_reg
    batch_size: Optional[int] = None  # None -> full batch
    clipnorm: Optional[float] = 1.0   # global grad-norm clip; None/0 disables
    adam_eps: float = 1e-7            # Keras default (torch default is 1e-8)
    amsgrad: bool = False             # AMSGrad variant of Adam (used by the original Keras MF-POD code)
    lr_schedule: str = 'none'         # 'none' (fixed lr) | 'plateau' (ReduceLROnPlateau on the monitored loss)
    lr_factor: float = 0.5            # plateau: multiply lr by this when the monitor stalls
    lr_patience: int = 30             # plateau: epochs without improvement before reducing (< patience)
    lr_min: float = 1e-6              # plateau: lower bound on lr
    log_every: int = 50
    device: str = 'cpu'

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------
def glorot_init(module: nn.Module, forget_bias: float = 1.0):
    """Glorot-uniform for all weight matrices (paper App. A), zero biases.
    LSTM forget-gate bias set to `forget_bias` (Keras' unit_forget_bias;
    the paper does not specify biases)."""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LSTM):
            for name, p in m.named_parameters():
                if name.startswith('weight'):
                    nn.init.xavier_uniform_(p)
                elif name.startswith('bias'):
                    nn.init.zeros_(p)
                    if name.startswith('bias_ih'):
                        h = m.hidden_size
                        with torch.no_grad():
                            p[h:2 * h] = forget_bias   # gate order i, f, g, o
    return module


def masked_mse(pred: torch.Tensor, target: torch.Tensor,
               weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Mean squared error over the non-NaN target entries. `weight` (shape of target, or
    of target without its last axis, e.g. (N, T) for (N, T, d)) gives a weighted mean."""
    good = ~torch.isnan(target)
    sq = (pred[good] - target[good]) ** 2
    if weight is None:
        return torch.mean(sq)
    if weight.dim() == target.dim() - 1:
        weight = weight.unsqueeze(-1)
    w = weight.expand_as(target)[good]
    return torch.sum(w * sq) / torch.sum(w)


def l2_penalty(model: nn.Module) -> torch.Tensor:
    terms = [p.pow(2).sum() for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    if not terms:
        return torch.zeros(())
    return torch.stack(terms).sum()


def count_params(model: nn.Module):
    """(trainable, total) parameter counts."""
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return tr, sum(p.numel() for p in model.parameters())


def resolve_device(name: str) -> str:
    """'auto' -> 'cuda' if available, else 'cpu'. (MPS is only used if asked for explicitly.)"""
    if name == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return name


def _to_tensors(xs, device):
    return [torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device) for x in xs]


# --------------------------------------------------------------------------
def fit(model: nn.Module,
        x_train: Sequence[np.ndarray], y_train: np.ndarray,
        x_val: Optional[Sequence[np.ndarray]] = None, y_val: Optional[np.ndarray] = None,
        cfg: TrainConfig = TrainConfig(),
        forward: Optional[Callable] = None,
        on_log: Optional[Callable[[dict], None]] = None,
        seed: Optional[int] = None,
        w_train: Optional[np.ndarray] = None) -> dict:
    """Train `model` in place. `forward(model, xs) -> prediction` defaults to
    `model(xs)` where xs is a list of input tensors. `w_train`: optional per-element
    loss weights for the training data (shape of y_train or y_train.shape[:-1]).
    Returns a history dict."""
    dev = torch.device(cfg.device)
    model.to(dev)
    fwd = forward or (lambda m, xs: m(xs))
    xt, yt = _to_tensors(x_train, dev), _to_tensors([y_train], dev)[0]
    wt = None if w_train is None else _to_tensors([w_train], dev)[0]
    if wt is not None and wt.shape[0] != yt.shape[0]:
        raise ValueError(f'w_train has {wt.shape[0]} rows, y_train {yt.shape[0]}')
    has_val = x_val is not None and y_val is not None and len(y_val) > 0
    if has_val:
        xv, yv = _to_tensors(x_val, dev), _to_tensors([y_val], dev)[0]

    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError('model has no trainable parameters')
    opt = torch.optim.Adam(params, lr=cfg.lr, eps=cfg.adam_eps, amsgrad=cfg.amsgrad)
    if cfg.lr_schedule == 'plateau':
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=cfg.lr_factor,
                                                           patience=cfg.lr_patience, min_lr=cfg.lr_min)
    elif cfg.lr_schedule == 'none':
        sched = None
    else:
        raise ValueError(f'unknown lr_schedule {cfg.lr_schedule!r}')
    gen = torch.Generator().manual_seed(seed) if seed is not None else None

    n = yt.shape[0]
    bs = n if not cfg.batch_size else min(cfg.batch_size, n)
    hist = {'loss': [], 'mse': [], 'val_mse': [], 'lr': []}
    best, best_state, best_epoch, wait = math.inf, None, -1, 0
    t0 = time.time()

    for epoch in range(cfg.epochs):
        model.train()
        order = torch.randperm(n, generator=gen) if bs < n else torch.arange(n)
        ep_loss = ep_mse = 0.0
        for start in range(0, n, bs):
            b = order[start:start + bs].to(dev)
            opt.zero_grad(set_to_none=True)
            pred = fwd(model, [x[b] for x in xt])
            mse = masked_mse(pred, yt[b], None if wt is None else wt[b])
            loss = mse + cfg.l2 * l2_penalty(model) if cfg.l2 else mse
            loss.backward()
            if cfg.clipnorm:
                torch.nn.utils.clip_grad_norm_(params, cfg.clipnorm)
            opt.step()
            if hasattr(model, 'after_step'):
                model.after_step()          # e.g. clamp optional rescale factors
            w = len(b) / n
            ep_loss += loss.item() * w
            ep_mse += mse.item() * w

        model.eval()
        with torch.no_grad():
            val_mse = masked_mse(fwd(model, xv), yv).item() if has_val else float('nan')
        hist['loss'].append(ep_loss); hist['mse'].append(ep_mse); hist['val_mse'].append(val_mse)

        monitor = val_mse if has_val else ep_mse
        hist['lr'].append(opt.param_groups[0]['lr'])
        if sched is not None:
            sched.step(monitor)
        if monitor < best:
            best, best_epoch, wait = monitor, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1

        stop = wait >= cfg.patience and epoch + 1 >= cfg.min_epochs
        last = stop or epoch + 1 == cfg.epochs
        if on_log and (epoch == 0 or (epoch + 1) % max(1, cfg.log_every) == 0 or last):
            el = time.time() - t0
            on_log({'epoch': epoch + 1, 'loss': ep_loss, 'mse': ep_mse, 'val_mse': val_mse,
                    'best_epoch': best_epoch + 1, 'epochs_per_sec': (epoch + 1) / max(el, 1e-9),
                    'elapsed_s': el})
        if stop:
            break

    if best_state is None:
        raise FloatingPointError(f'no finite {"val_mse" if has_val else "mse"} in {len(hist["loss"])} epochs '
                                 '(diverged from the start?)')
    model.load_state_dict(best_state)
    model.eval()
    hist.update(best_epoch=best_epoch + 1, best_monitor=best, epochs_run=len(hist['loss']),
                monitored='val_mse' if has_val else 'mse')
    return hist


@torch.no_grad()
def predict(model: nn.Module, xs: Sequence[np.ndarray], forward: Optional[Callable] = None,
            device: str = 'cpu') -> np.ndarray:
    model.to(device).eval()
    fwd = forward or (lambda m, x: m(x))
    return fwd(model, _to_tensors(xs, torch.device(device))).cpu().numpy()
