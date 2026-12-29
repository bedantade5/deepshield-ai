"""Compute device selection and mixed-precision helpers."""

from __future__ import annotations

import torch

from deepshield.utils.logger import get_logger

logger = get_logger(__name__)


def resolve_device(preferred: str = "auto") -> torch.device:
    """Resolve PyTorch execution device (`auto`, `cpu`, `cuda`, `cuda:0`, `mps`)."""
    choice = preferred.strip().lower()
    if choice == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
        logger.info("Resolved compute device (auto): %s", dev)
        return dev

    if choice.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("Requested %r but CUDA is unavailable; falling back to cpu.", preferred)
        return torch.device("cpu")

    if choice == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        logger.warning("Requested 'mps' but MPS is unavailable; falling back to cpu.")
        return torch.device("cpu")

    return torch.device(preferred)
