"""Audio-visual synchronization loss (BCE + cosine contrastive margin)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SynchronizationLoss(nn.Module):
    """Combines pairwise BCE-with-logits and cosine contrastive margin loss.

    Targets use `1.0` for matching (synchronized) audio-video pairs and `0.0` for
    temporally shifted non-matching pairs.
    """

    def __init__(
        self,
        contrastive_margin: float = 0.3,
        contrastive_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.margin = float(contrastive_margin)
        self.contrastive_weight = float(contrastive_weight)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        cosine_sim: torch.Tensor | None = None,
        sample_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits_flat = logits.reshape(-1)
        targets_f = targets.reshape(-1).to(dtype=logits_flat.dtype)

        bce = F.binary_cross_entropy_with_logits(logits_flat, targets_f, reduction="none")

        if cosine_sim is not None and self.contrastive_weight > 0.0:
            cos_flat = cosine_sim.reshape(-1).to(dtype=logits_flat.dtype)
            pos_loss = targets_f * (1.0 - cos_flat)
            neg_loss = (1.0 - targets_f) * torch.clamp(cos_flat - self.margin, min=0.0)
            total_per_sample = bce + self.contrastive_weight * (pos_loss + neg_loss)
        else:
            total_per_sample = bce

        if sample_mask is not None:
            mask_f = sample_mask.reshape(-1).to(dtype=total_per_sample.dtype)
            return (total_per_sample * mask_f).sum() / mask_f.sum().clamp(min=1.0)
        return total_per_sample.mean()
