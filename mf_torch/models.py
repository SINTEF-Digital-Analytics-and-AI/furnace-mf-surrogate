"""
mf_torch/models.py -- models compared on the shared data + trainer.

ProgressiveMFNetwork
    PyTorch implementation of the progressive multi-fidelity network of
    Conti, Guo, Frangi & Manzoni, CMAME 455 (2026) 118881, Sec. 2:
      * level l encodes its own input:     h(l)     = Phi(l)(x(l))
      * latents are concatenated:          h_tot(l) = [h(0) ... h(l)]
      * additive output:                   y(l)     = y(l-1) + Psi(l)(h_tot(l)),  y(-1) = 0
      * levels are trained sequentially; when level l is trained, ALL
        encoders and decoders of levels j < l are frozen (Eq. 4).
      * online use follows Algorithm 1: given inputs for levels 0..l_bar,
        return y(l_bar).
    Encoders are chosen per level by modality ('dense' feed-forward for
    scalar signals / parameters, 'lstm' for time series); the decoder type
    (LSTM + linear head onto the HF POD coefficients) is the same at every level.

    Options that reproduce the authors' TF code (progressive_MF/src/progressive_network.py)
    instead of the paper -- both off by default:
      * `freeze='encoders'`: when a level is added only the earlier ENCODERS are
        frozen; earlier decoders (and earlier rescale factors) keep training with
        every new level. This is what the TF code actually does: it sets
        `prev_model.encoder.trainable = False`, while `output_prev.trainable = False`
        acts on a tensor and has no effect, so the previous decoders stay in the
        optimiser (verified from saved weights of a run of that code: level-0
        decoder weights change by 24-41 % while level 1 trains). Earlier levels'
        standalone predictions are then no longer preserved.
      * `latent_rescale=True`: learnable scalars (initialised at 0) on the previous
        latents (TF RescaleLayer). Keras' MinMaxNorm(0, 1) on a single scalar only
        bounds its magnitude, so the TF factors live in [-1, 1] (learned values
        of -0.49 / -0.58 were observed); reproduced here the same way.

MFPODLSTM
    The MF-POD LSTM of the original MF-POD code: the *unchanged*
    `MultiFidelityNN` class from mf_torch/mfnn.py, fed the
    feature-wise concatenation of its inputs.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from .training import glorot_init


# --------------------------------------------------------------------------
# Building blocks (all layers return full sequences; tanh activations)
# --------------------------------------------------------------------------
class _LSTMStack(nn.Module):
    def __init__(self, d_in: int, hidden: Sequence[int]):
        super().__init__()
        self.layers = nn.ModuleList()
        for h in hidden:
            self.layers.append(nn.LSTM(d_in, h, batch_first=True))
            d_in = h
        self.d_out = d_in

    def forward(self, x):
        for lstm in self.layers:
            x, _ = lstm(x)
        return x


class DenseEncoder(nn.Module):
    """Feed-forward encoder applied pointwise in time: [Linear+tanh]* -> Linear."""
    def __init__(self, d_in: int, hidden: Sequence[int], d_latent: int):
        super().__init__()
        layers, d = [], d_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.Tanh()]
            d = h
        layers.append(nn.Linear(d, d_latent))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class LSTMEncoder(nn.Module):
    """Recurrent encoder for time series: LSTM stack -> Linear to the latent."""
    def __init__(self, d_in: int, hidden: Sequence[int], d_latent: int):
        super().__init__()
        self.rnn = _LSTMStack(d_in, hidden)
        self.head = nn.Linear(self.rnn.d_out, d_latent)

    def forward(self, x):
        return self.head(self.rnn(x))


class LSTMDecoder(nn.Module):
    """Spatio-temporal decoder: LSTM stack -> Linear onto the HF POD coefficients."""
    def __init__(self, d_in: int, hidden: Sequence[int], d_out: int):
        super().__init__()
        self.rnn = _LSTMStack(d_in, hidden)
        self.head = nn.Linear(self.rnn.d_out, d_out)

    def forward(self, x):
        return self.head(self.rnn(x))


ENCODERS = {'dense': DenseEncoder, 'lstm': LSTMEncoder}


class ProgressiveLevel(nn.Module):
    def __init__(self, level: int, d_in: int, d_latent: int, d_latent_tot: int,
                 d_out: int, encoder: str, enc_hidden: Sequence[int],
                 dec_hidden: Sequence[int], latent_rescale: bool):
        super().__init__()
        self.level = level
        self.encoder = ENCODERS[encoder](d_in, enc_hidden, d_latent)
        self.decoder = LSTMDecoder(d_latent_tot, dec_hidden, d_out)
        self.rescale = (nn.Parameter(torch.zeros(level))
                        if latent_rescale and level > 0 else None)


# --------------------------------------------------------------------------
class ProgressiveMFNetwork(nn.Module):
    def __init__(self, d_out: int, dec_hidden: Sequence[int] = (32, 32),
                 latent_rescale: bool = False, init: str = 'glorot', freeze: str = 'all'):
        super().__init__()
        if freeze not in ('all', 'encoders'):
            raise ValueError(f"freeze must be 'all' (full freezing, paper) or 'encoders' "
                             f"(partial freezing, published code), got {freeze!r}")
        self.freeze = freeze
        self.d_out = d_out
        self.dec_hidden = list(dec_hidden)
        self.latent_rescale = latent_rescale
        self.init = init
        self.levels = nn.ModuleList()
        self.level_specs: List[Dict] = []

    # ---- construction ------------------------------------------------------
    @property
    def n_levels(self) -> int:
        return len(self.levels)

    def add_level(self, d_in: int, d_latent: int, encoder: str = 'lstm',
                  enc_hidden: Sequence[int] = (32,), name: Optional[str] = None):
        """Freeze the existing levels (all of each level for freeze='all', only their
        encoders for freeze='encoders'), then append a new trainable level."""
        if self.freeze == 'all':
            self.freeze_levels(range(self.n_levels))
        else:
            for l in range(self.n_levels):
                for p in self.levels[l].encoder.parameters():
                    p.requires_grad_(False)
        l = self.n_levels
        d_tot = sum(s['d_latent'] for s in self.level_specs) + d_latent
        lvl = ProgressiveLevel(l, d_in, d_latent, d_tot, self.d_out, encoder,
                               list(enc_hidden), self.dec_hidden, self.latent_rescale)
        if self.init == 'glorot':
            glorot_init(lvl)
        self.levels.append(lvl)
        self.level_specs.append(dict(d_in=d_in, d_latent=d_latent, encoder=encoder,
                                     enc_hidden=list(enc_hidden), name=name or f'level{l}'))
        return lvl

    def freeze_levels(self, which):
        for l in which:
            for p in self.levels[l].parameters():
                p.requires_grad_(False)

    def spec(self) -> Dict:
        return dict(d_out=self.d_out, dec_hidden=self.dec_hidden, freeze=self.freeze,
                    latent_rescale=self.latent_rescale, levels=self.level_specs)

    @classmethod
    def from_spec(cls, spec: Dict) -> 'ProgressiveMFNetwork':
        net = cls(spec['d_out'], spec['dec_hidden'], spec['latent_rescale'], init='none',
                  freeze=spec.get('freeze', 'all'))
        for s in spec['levels']:
            net.add_level(s['d_in'], s['d_latent'], s['encoder'], s['enc_hidden'], s['name'])
        net.freeze_levels(range(net.n_levels))
        return net

    # ---- forward (Algorithm 1) ---------------------------------------------
    def forward_all(self, xs: Sequence[torch.Tensor], upto: Optional[int] = None):
        """Return [y(0), ..., y(l_bar)] with l_bar = min(len(xs), n_levels, upto+1) - 1."""
        L = min(len(xs), self.n_levels, self.n_levels if upto is None else upto + 1)
        if L == 0:
            raise ValueError('need at least the level-0 input')
        latents, outs, y = [], [], None
        for l in range(L):
            lvl = self.levels[l]
            latents.append(lvl.encoder(xs[l]))
            if lvl.rescale is not None:
                s = lvl.rescale
                h_tot = torch.cat([latents[j] * s[j] for j in range(l)] + [latents[l]], dim=-1)
            else:
                h_tot = torch.cat(latents, dim=-1)
            corr = lvl.decoder(h_tot)
            y = corr if y is None else y + corr
            outs.append(y)
        return outs

    def forward(self, xs: Sequence[torch.Tensor], upto: Optional[int] = None):
        return self.forward_all(xs, upto)[-1]

    def after_step(self):
        if self.latent_rescale:
            with torch.no_grad():
                for lvl in self.levels:
                    if lvl.rescale is not None and lvl.rescale.requires_grad:
                        lvl.rescale.clamp_(-1.0, 1.0)   # as Keras MinMaxNorm on a scalar


# --------------------------------------------------------------------------
class MFPODLSTM(nn.Module):
    """Baseline from the original MF-POD code (architecture code imported unchanged)."""
    def __init__(self, params: Dict, d_in: int, d_out: int, init: str = 'glorot'):
        super().__init__()
        from mf_torch.mfnn import MultiFidelityNN
        self.params = dict(params)
        self.d_in, self.d_out = d_in, d_out
        self.net = MultiFidelityNN(self.params, d_in, d_out)
        if init == 'glorot':
            glorot_init(self.net)

    def forward(self, xs: Sequence[torch.Tensor]):
        return self.net(torch.cat(list(xs), dim=-1))

    def spec(self) -> Dict:
        return dict(params=self.params, d_in=self.d_in, d_out=self.d_out)


# --------------------------------------------------------------------------
class LiftFeatureMLP(nn.Module):
    """Dense network applied to each time step separately (methods D-F of run_pod_sweep.py, not in the paper):
    a linear path plus a small tanh MLP, so it contains the linear lift as a special case.
    Input: (B, T, d_in) features (e.g. 'lift_x'); output: (B, T, d_out)."""
    def __init__(self, d_in: int, d_out: int, hidden: int = 64, layers: int = 2):
        super().__init__()
        self.linear = nn.Linear(d_in, d_out)
        if layers == 0:          # linear only: the lift itself, trained by gradient descent (sanity check)
            self.mlp = None
        else:
            mods, d = [], d_in
            for _ in range(layers):
                mods += [nn.Linear(d, hidden), nn.Tanh()]
                d = hidden
            mods.append(nn.Linear(d, d_out))
            self.mlp = nn.Sequential(*mods)
        glorot_init(self)

    def forward(self, xs: Sequence[torch.Tensor]):
        x = torch.cat(list(xs), dim=-1)
        return self.linear(x) if self.mlp is None else self.linear(x) + self.mlp(x)
