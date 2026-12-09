"""Device resolution and reproducibility utilities."""

from __future__ import annotations

import os
import random

import numpy as np
import torch

from adain.config import DeviceKind


def resolve_device(kind: DeviceKind | str = DeviceKind.AUTO) -> torch.device:
    """Map a device policy to a concrete ``torch.device``.

    Raises:
        RuntimeError: If an explicit accelerator is requested but unavailable.
    """
    kind = DeviceKind(kind)
    if kind is DeviceKind.AUTO:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if kind is DeviceKind.CUDA and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if kind is DeviceKind.MPS and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available")
    return torch.device(kind.value)


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch RNGs.

    Args:
        seed: Global seed value.
        deterministic: Force deterministic cuDNN kernels at the cost of throughput.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
