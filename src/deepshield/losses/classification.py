"""Classification losses with class-imbalance handling."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_pos_weight_from_labels(
    labels: Sequence[int] | np.ndarray,
    max_weight: float = 10.0,
) -> float:
    """Compute positive-class weight `(num_neg / num_pos)` clamped to `[1/max, max]`."""
    arr = np.asarray(labels, dtype=np.int64)
    if arr.size == 0:
        return 1.0
    n_pos = int(np.sum(arr == 1))
    n_neg = int(np.sum(arr == 0))
    if n_pos == 0 or n_neg == 0:
        return 1.0
    raw_weight = float(n_neg) / float(n_pos)
    return float(max(1.0 / max_weight, min(max_weight, raw_weight)))


def compute_class_weights_from_labels(
    labels: Sequence[int] | np.ndarray,
    num_classes: int = 5,
    max_weight: float = 10.0,
) -> torch.Tensor:
    """Compute balanced inverse-frequency class weights for multi-class CrossEntropy."""
    arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(arr, minlength=num_classes).astype(np.float64)
    total = float(arr.size)
    weights = np.ones((num_classes,), dtype=np.float32)
    nonzero = counts > 0
    if np.any(nonzero) and total > 0:
        weights[nonzero] = (total / (float(np.sum(nonzero)) * counts[nonzero])).astype(np.float32)
        weights = np.clip(weights, 1.0 / max_weight, max_weight)
    return torch.from_numpy(weights)


class BinaryClassificationLoss(nn.Module):
    """Binary BCE-with-logits loss supporting `pos_weight`, label smoothing, and masks."""

    def __init__(
        self,
        pos_weight: float | torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if not 0.0 <= label_smoothing < 0.5:
            raise ValueError(f"label_smoothing must be in [0, 0.5), got {label_smoothing}.")
        self.label_smoothing = float(label_smoothing)
        if pos_weight is not None:
            pw_tensor = (
                pos_weight.clone().detach().float()
                if isinstance(pos_weight, torch.Tensor)
                else torch.tensor([float(pos_weight)], dtype=torch.float32)
            )
            self.register_buffer("pos_weight", pw_tensor)
        else:
            self.pos_weight: torch.Tensor | None = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        sample_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits_flat = logits.reshape(-1)
        targets_float = targets.reshape(-1).to(dtype=logits_flat.dtype)
        if self.label_smoothing > 0.0:
            targets_float = targets_float * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing

        pw = self.pos_weight.to(device=logits_flat.device, dtype=logits_flat.dtype) if self.pos_weight is not None else None
        per_sample = F.binary_cross_entropy_with_logits(
            logits_flat,
            targets_float,
            pos_weight=pw,
            reduction="none",
        )
        if sample_mask is not None:
            mask_f = sample_mask.reshape(-1).to(dtype=per_sample.dtype)
            denom = mask_f.sum().clamp(min=1.0)
            return (per_sample * mask_f).sum() / denom
        return per_sample.mean()


class MulticlassClassificationLoss(nn.Module):
    """Weighted Cross-Entropy loss for four-class manipulation classification."""

    def __init__(
        self,
        class_weights: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.clone().detach().float())
        else:
            self.class_weights: torch.Tensor | None = None
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        weight = self.class_weights.to(device=logits.device, dtype=logits.dtype) if self.class_weights is not None else None
        return F.cross_entropy(
            logits,
            targets.long(),
            weight=weight,
            label_smoothing=self.label_smoothing,
        )
