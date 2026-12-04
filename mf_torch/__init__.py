"""PyTorch multi-fidelity models sharing one data pipeline and one trainer.

    mf_torch.data      build_dataset / DataConfig   (shared data prep)
    mf_torch.training  fit / TrainConfig            (shared training loop)
    mf_torch.models    ProgressiveMFNetwork (Conti et al. 2026), MFPODLSTM (MF_POD baseline)
"""
import os as _os
import sys as _sys

_REPO_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
