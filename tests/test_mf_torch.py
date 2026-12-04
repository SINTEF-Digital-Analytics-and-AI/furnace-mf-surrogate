"""Property tests for mf_torch (no data files needed). Run: python -m pytest tests/test_mf_torch.py -q"""
import copy
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mf_torch.models import ProgressiveMFNetwork, MFPODLSTM          # noqa: E402
from mf_torch.training import fit, TrainConfig, l2_penalty, masked_mse, glorot_init  # noqa: E402
from mf_torch.data import (sliding_windows, lagged_features,          # noqa: E402
                           fit_linear_lift, apply_linear_lift, window_weights,
                           crossfit_linear_lift)

N, T, D_OUT = 12, 10, 5
rng = np.random.default_rng(0)
X0 = rng.normal(size=(N, T, 1)).astype(np.float32)
X1 = rng.normal(size=(N, T, 3)).astype(np.float32)
X2 = rng.normal(size=(N, T, 1)).astype(np.float32)
Y = rng.normal(size=(N, T, D_OUT)).astype(np.float32)
CFG = TrainConfig(epochs=15, patience=100, lr=1e-2, l2=1e-4)


def _net(rescale=False):
    torch.manual_seed(0)
    return ProgressiveMFNetwork(D_OUT, dec_hidden=[8, 8], latent_rescale=rescale)


def test_shapes_and_algorithm1():
    net = _net()
    net.add_level(1, 2, 'dense', [8])
    net.add_level(3, 2, 'lstm', [8])
    xs = [torch.tensor(X0), torch.tensor(X1)]
    outs = net.forward_all(xs)
    assert len(outs) == 2 and outs[1].shape == (N, T, D_OUT)
    # decoder input dims follow d_tot = sum of latents
    assert net.levels[1].decoder.rnn.layers[0].input_size == 4
    # y(1) = y(0) + Psi(1)([h0, h1])
    h0 = net.levels[0].encoder(xs[0]); h1 = net.levels[1].encoder(xs[1])
    y1 = net.levels[0].decoder(h0) + net.levels[1].decoder(torch.cat([h0, h1], -1))
    assert torch.allclose(outs[1], y1, atol=1e-6)
    # online use with fewer inputs returns the lower-level prediction
    assert torch.allclose(net(xs[:1]), outs[0])


def test_previous_levels_frozen_and_unchanged():
    net = _net()
    net.add_level(1, 2, 'dense', [8])
    fit(net, [X0], Y, [X0], Y, CFG)
    snap0 = copy.deepcopy(net.levels[0].state_dict())
    y0_before = net([torch.tensor(X0)]).detach().clone()

    net.add_level(3, 2, 'lstm', [8])
    assert not any(p.requires_grad for p in net.levels[0].parameters())
    assert all(p.requires_grad for p in net.levels[1].parameters())
    fit(net, [X0, X1], Y, [X0, X1], Y, CFG)

    for k, v in net.levels[0].state_dict().items():      # encoder AND decoder untouched
        assert torch.equal(v, snap0[k]), k
    # outputs: equal up to float32 round-off (frozen params may take a different kernel path)
    assert torch.allclose(net([torch.tensor(X0)]).detach(), y0_before, rtol=1e-5, atol=1e-6)


def test_l2_only_on_trainable_weight_matrices():
    net = _net()
    net.add_level(1, 2, 'dense', [8])
    p0 = l2_penalty(net).item()
    manual = sum(p.pow(2).sum().item() for p in net.parameters() if p.ndim >= 2)
    assert np.isclose(p0, manual, rtol=1e-6)
    net.add_level(3, 2, 'lstm', [8])
    lvl1 = sum(p.pow(2).sum().item() for p in net.levels[1].parameters() if p.ndim >= 2)
    assert np.isclose(l2_penalty(net).item(), lvl1, rtol=1e-6)


def test_glorot_init_and_forget_bias():
    net = _net()
    lvl = net.add_level(3, 2, 'lstm', [8])
    lstm = lvl.encoder.rnn.layers[0]
    lim = np.sqrt(6 / (lstm.weight_ih_l0.shape[0] + lstm.weight_ih_l0.shape[1]))
    assert lstm.weight_ih_l0.abs().max() <= lim + 1e-6
    b = lstm.bias_ih_l0.detach(); h = lstm.hidden_size
    assert torch.all(b[h:2 * h] == 1) and torch.all(b[:h] == 0) and torch.all(lstm.bias_hh_l0 == 0)


def test_optional_rescale_starts_as_previous_level():
    net = _net(rescale=True)
    net.add_level(1, 2, 'dense', [8])
    net.add_level(3, 2, 'lstm', [8])
    assert net.levels[1].rescale.shape == (1,) and net.levels[1].rescale.item() == 0
    fit(net, [X0, X1], Y, None, None, CFG)
    s = net.levels[1].rescale.detach()
    assert torch.all((s >= -1) & (s <= 1))


def test_freeze_encoders_mode_keeps_decoders_trainable():
    torch.manual_seed(0)
    net = ProgressiveMFNetwork(D_OUT, dec_hidden=[8, 8], freeze='encoders')
    net.add_level(1, 2, 'dense', [8])
    fit(net, [X0], Y, [X0], Y, CFG)
    enc0 = copy.deepcopy(net.levels[0].encoder.state_dict())
    dec0 = copy.deepcopy(net.levels[0].decoder.state_dict())
    net.add_level(3, 2, 'lstm', [8])
    assert not any(p.requires_grad for p in net.levels[0].encoder.parameters())
    assert all(p.requires_grad for p in net.levels[0].decoder.parameters())
    fit(net, [X0, X1], Y, [X0, X1], Y, CFG)
    for k, v in net.levels[0].encoder.state_dict().items():
        assert torch.equal(v, enc0[k])                      # encoder frozen
    assert any(not torch.equal(v, dec0[k]) for k, v in net.levels[0].decoder.state_dict().items())


def test_early_stopping_restores_best_copy():
    torch.manual_seed(0)
    net = MFPODLSTM(dict(lay=2, nodes=8, lay_dense=1, nodes_dense=8, dropout=0.0), 4, D_OUT)
    X = np.concatenate([X0, X1], -1)
    h = fit(net, [X0, X1], Y, [X0, X1], Y * 0 + 100, TrainConfig(epochs=30, patience=5, lr=1e-2))
    with torch.no_grad():
        val = masked_mse(net([torch.tensor(X0), torch.tensor(X1)]), torch.tensor(Y * 0 + 100)).item()
    assert np.isclose(val, h['best_monitor'], rtol=1e-5)


def test_nan_mask_and_windows():
    y = torch.tensor([[1.0, np.nan]]); p = torch.tensor([[3.0, 100.0]])
    assert masked_mse(p, y).item() == 4.0
    a = np.arange(2 * 7).reshape(2, 7, 1)
    (w,) = sliding_windows([a], 3)
    assert w.shape == (2 * 5, 3, 1) and w[4, -1, 0] == 6      # last window kept


def test_linear_lift_recovers_known_lagged_map():
    r = np.random.default_rng(1)
    R, Tn, p, lags = 6, 40, 4, (0, 1, 3)
    lf = r.normal(size=(R, Tn, p))
    W_true = r.normal(size=(p * len(lags) + 1, p))
    hf = lagged_features(lf, lags) @ W_true
    X = lagged_features(lf, lags)
    assert X.shape == (R, Tn, p * len(lags) + 1)
    assert np.allclose(X[:, 0, p:2 * p], lf[:, 0])            # lag 1 at t=0 is edge-padded
    assert np.allclose(X[:, 5, 2 * p:3 * p], lf[:, 2])        # lag 3 at t=5 is t=2
    assert np.all(X[..., -1] == 1.0)                          # constant column
    lift = fit_linear_lift(lf, hf, lags, ridge=0.0)
    assert np.abs(apply_linear_lift(lift, lf) - hf).max() < 1e-9
    assert fit_linear_lift(lf, hf, lags, ridge=1e-2)['W'].shape == W_true.shape


def test_crossfit_lift_is_out_of_fold():
    r = np.random.default_rng(2)
    R, Tn, p, lags = 6, 30, 3, (0, 2)
    lf = r.normal(size=(R, Tn, p))
    hf = lagged_features(lf, lags) @ r.normal(size=(p * len(lags) + 1, p)) + 0.5 * r.normal(size=(R, Tn, p))
    loo = crossfit_linear_lift(lf, hf, lags, 1e-6, -1)
    for i in (0, 4):                                          # each run predicted by a lift without it
        rest = np.arange(R) != i
        ref = apply_linear_lift(fit_linear_lift(lf[rest], hf[rest], lags, 1e-6), lf[i:i + 1])
        assert np.allclose(loo[i], ref[0])
    insample = apply_linear_lift(fit_linear_lift(lf, hf, lags, 1e-6), lf)
    assert np.abs(hf - loo).mean() > np.abs(hf - insample).mean()   # out-of-fold residual is larger
    k3 = crossfit_linear_lift(lf, hf, lags, 1e-6, 3, seed=1)
    assert k3.shape == hf.shape and np.allclose(k3, crossfit_linear_lift(lf, hf, lags, 1e-6, 3, seed=1))
    assert np.allclose(crossfit_linear_lift(lf, hf, lags, 1e-6, 99), loo)   # K >= R = leave-one-out


def test_coverage_weights_equalise_steps():
    n_runs, n_t, L = 3, 12, 4
    a = np.broadcast_to(np.arange(n_t)[None, :, None], (n_runs, n_t, 1)).copy()
    (win,) = sliding_windows([a], L)
    w = window_weights(n_runs, n_t, L)
    assert w.shape == win.shape[:2] and np.isclose(w.mean(), 1.0)
    tot = np.bincount(win[..., 0].ravel(), weights=w.ravel(), minlength=n_t)
    assert np.allclose(tot, tot[0])                            # every step carries equal total weight
    assert np.all(window_weights(n_runs, n_t, L, mode='none') == 1)
    (full,) = sliding_windows([a], 0)                          # 0 = whole run
    assert full.shape == (n_runs, n_t, 1)
    assert np.allclose(window_weights(n_runs, n_t, 0), 1.0)    # one window per run -> uniform


def test_weighted_mse_and_fit_with_weights():
    p, y = torch.tensor([[[1.0], [3.0]]]), torch.zeros(1, 2, 1)
    assert np.isclose(masked_mse(p, y, torch.tensor([[1.0, 1.0]])).item(), 5.0)
    assert np.isclose(masked_mse(p, y, torch.tensor([[1.0, 0.0]])).item(), 1.0)
    torch.manual_seed(0)
    net = MFPODLSTM(dict(lay=1, nodes=8, lay_dense=1, nodes_dense=8, dropout=0.0), 1, D_OUT)
    h = fit(net, [X0], Y, cfg=TrainConfig(epochs=3, lr=1e-2), w_train=np.ones((N, T), np.float32))
    assert h['epochs_run'] == 3
