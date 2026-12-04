#!/usr/bin/env python
"""timing_benchmark.py -- cost of the surrogates for one 30 h run, both on the same machine.

Times the full online pipeline from the 2D field of one run to the 3D field on the evaluated region,
with the array shapes of the paper's models (weights are random: run time does not depend on them):

  linear lift (48 modes)   2D field (685 nodes x 61 steps) -> z = [ (R^T Phi_3)^T u_2 ; Phi_2^T u_2 ]
                           (48 + 64 coefficients) -> lagged regressors (7 lags + constant = 785)
                           -> W (785 x 48) -> Phi_3 (5451 x 48) -> 3D field
  MF-POD (16 modes)        rotated 2D coefficients (16) + net energy + pyrometer -> LSTM over the whole run
                           (2 x 64 LSTM, dense 32), ensemble of 10 -> correction + rotated coefficients -> 3D field
  MF-POD (48 modes)        as above with 48 coefficients + net energy, ensemble of 5 (the L2-0 models of Fig. 5)

plus the offline steps: fitting the lift (22 training runs, ridge solve) and the POD bases with projections.
Prints a table and writes results/timing_bench/summary.csv. Needs numpy, scikit-learn and torch.

    python timing_benchmark.py
"""
import csv
import os
import platform
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.utils.extmath import randomized_svd

N3, N2, T = 5451, 685, 61                 # evaluated 3D nodes, filtered 2D nodes, time steps per run
N_TRAIN, N_RUNS = 22, 35
LAGS = (0, 1, 2, 4, 8, 16, 32)
N2D = 64
REPEATS = 7                               # report the median of REPEATS timings, each the mean of n calls
torch.set_num_threads(os.cpu_count())
rng = np.random.default_rng(0)


class MultiFidelityNN(nn.Module):         # as in mf_torch/mfnn.py (MF-POD baseline)
    def __init__(self, d_in, d_out, nodes=64, lay=2, nodes_dense=32):
        super().__init__()
        self.lstm = nn.ModuleList([nn.LSTM(d_in if i == 0 else nodes, nodes, batch_first=True) for i in range(lay)])
        self.dense = nn.Linear(nodes, nodes_dense)
        self.out = nn.Linear(nodes_dense, d_out)

    def forward(self, x):
        for layer in self.lstm:
            x, _ = layer(x)
        return self.out(self.dense(x))


def timeit(f, n):
    f()
    out = []
    for _ in range(REPEATS):
        t = time.perf_counter()
        for _ in range(n):
            f()
        out.append((time.perf_counter() - t) / n)
    return float(np.median(out))


def lagged(Z):
    """(T, q) -> (T, q * len(LAGS) + 1); missing past steps repeat the first step."""
    idx = [np.maximum(np.arange(T) - k, 0) for k in LAGS]
    return np.hstack([Z[i] for i in idx] + [np.ones((T, 1))])


def lift_case(n3=48):
    H = rng.standard_normal((N2, n3))             # (R^T Phi_3): rotation followed by projection, precomputed
    P2 = rng.standard_normal((N2, N2D))
    W = rng.standard_normal((len(LAGS) * (n3 + N2D) + 1, n3))
    P3 = rng.standard_normal((N3, n3))
    u2 = rng.standard_normal((N2, T))
    def run():
        Z = np.hstack([u2.T @ H, u2.T @ P2])      # (T, n3 + 64)
        c = lagged(Z) @ W                         # (T, n3)
        return P3 @ c.T                           # (N3, T)
    return run, W.shape[0]


def mfpod_case(n3, members, n_scalar):
    H = rng.standard_normal((N2, n3))
    P3 = rng.standard_normal((N3, n3))
    u2 = rng.standard_normal((N2, T))
    s = torch.randn(1, T, n_scalar)
    nets = [MultiFidelityNN(n3 + n_scalar, n3).eval() for _ in range(members)]
    def run():
        with torch.no_grad():
            a_rot = u2.T @ H                                              # (T, n3)
            x = torch.cat([torch.from_numpy(a_rot[None]).float(), s], -1)  # (1, T, n3 + n_scalar)
            d = torch.stack([m(x) for m in nets]).mean(0)[0].numpy()      # ensemble mean correction
            return P3 @ (a_rot + d).T
    return run, sum(p.numel() for p in nets[0].parameters())


def fit_case(n3=48):
    X = rng.standard_normal((N_TRAIN * T, len(LAGS) * (n3 + N2D) + 1))
    Y = rng.standard_normal((N_TRAIN * T, n3))
    def run():
        sc = np.abs(X).max(0)
        Xs = X / sc
        G = Xs.T @ Xs
        G[np.diag_indices_from(G)] += 1e-10 * np.mean(np.diag(G))
        return np.linalg.solve(G, Xs.T @ Y) / sc[:, None]
    return run


def pod_case(n3=48):
    U3 = rng.standard_normal((N3, N_TRAIN * T)); U2 = rng.standard_normal((N2, N_TRAIN * T))
    A3 = rng.standard_normal((N3, N_RUNS * T)); A2 = rng.standard_normal((N2, N_RUNS * T))
    def run():
        P3 = randomized_svd(U3, n_components=64, random_state=0)[0][:, :n3]
        P2 = randomized_svd(U2, n_components=N2D, random_state=0)[0]
        return P3.T @ A3, P2.T @ A2
    return run


def cpu_name():
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    rows = []
    lift, n_reg = lift_case(48)
    rows.append(('lift-48', f'linear lift, 48 modes ({n_reg} regressors): 2D field -> 3D field, one run', timeit(lift, 200)))
    m16, p16 = mfpod_case(16, 10, 2)
    rows.append(('mfpod-16', f'MF-POD, 16 modes, 10 members ({p16} parameters each): 2D field -> 3D field, one run', timeit(m16, 20)))
    m48, p48 = mfpod_case(48, 5, 1)
    rows.append(('mfpod-48', f'MF-POD, 48 modes, 5 members ({p48} parameters each): 2D field -> 3D field, one run', timeit(m48, 20)))
    rows.append(('fit-48', 'fitting the linear lift, 48 modes, 22 training runs (one ridge penalty)', timeit(fit_case(48), 5)))
    rows.append(('pod', 'POD bases (3D 48 + 2D 64 modes) and projections of 35 runs', timeit(pod_case(48), 3)))
    machine = (f'{cpu_name()}, {os.cpu_count()} CPUs, {platform.system()}; numpy {np.__version__}, '
               f'torch {torch.__version__}, {torch.get_num_threads()} threads')
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'timing_bench')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['key', 'item', 'seconds', 'machine'])
        for k, item, s in rows:
            w.writerow([k, item, f'{s:.6g}', machine])
    print(machine)
    for k, item, s in rows:
        print(f'{s * 1e3:10.3f} ms  {item}')


if __name__ == '__main__':
    main()
