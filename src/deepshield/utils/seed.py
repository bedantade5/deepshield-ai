"""Deterministic random seed utilities."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int = 42, deterministic_torch: bool = False) -> int:
    """Set random seeds across Python, NumPy, and (if installed) PyTorch.

    Args:
        seed: Non-negative integer seed value.
        deterministic_torch: When True and PyTorch is available, enable deterministic
            cuDNN behavior.

    Returns:
        The seed value applied.
    """
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}.")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    return seed
