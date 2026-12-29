"""Multitask loss combining 4-class fusion and auxiliary visual/audio heads."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepshield.losses.classification import BinaryClassificationLoss


class MultitaskFusionLoss(nn.Module):
    """Joint 4-class Cross-Entropy + masked auxiliary visual and audio BCE losses."""

    def __init__(
        self,
        class_weights: torch.Tensor | None = None,
        visual_pos_weight: float | None = None,
        audio_pos_weight: float | None = None,
        aux_loss_weight: float = 0.3,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.clone().detach().float())
        else:
            self.class_weights: torch.Tensor | None = None
        self.label_smoothing = float(label_smoothing)
        self.aux_loss_weight = float(aux_loss_weight)

        self.visual_bce = BinaryClassificationLoss(
            pos_weight=visual_pos_weight, label_smoothing=0.0
        )
        self.audio_bce = BinaryClassificationLoss(
            pos_weight=audio_pos_weight, label_smoothing=0.0
        )

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: torch.Tensor,
        visual_targets: torch.Tensor,
        audio_targets: torch.Tensor,
        sample_mask: torch.Tensor | None = None,
        visual_available: torch.Tensor | None = None,
        audio_available: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        logits = outputs["logits"]
        weight = (
            self.class_weights.to(device=logits.device, dtype=logits.dtype)
            if self.class_weights is not None
            else None
        )
        per_sample_ce = F.cross_entropy(
            logits,
            targets.long(),
            weight=weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        if sample_mask is not None:
            m_f = sample_mask.reshape(-1).to(dtype=per_sample_ce.dtype)
            main_loss = (per_sample_ce * m_f).sum() / m_f.sum().clamp(min=1.0)
        else:
            main_loss = per_sample_ce.mean()

        if self.aux_loss_weight > 0.0:
            v_mask = sample_mask
            if visual_available is not None:
                v_mask = (
                    visual_available.bool()
                    if v_mask is None
                    else (v_mask.bool() & visual_available.bool())
                )
            a_mask = sample_mask
            if audio_available is not None:
                a_mask = (
                    audio_available.bool()
                    if a_mask is None
                    else (a_mask.bool() & audio_available.bool())
                )

            v_loss = (
                self.visual_bce(outputs["visual_logits"], visual_targets, sample_mask=v_mask)
                if (v_mask is None or bool(v_mask.any()))
                else torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
            )
            a_loss = (
                self.audio_bce(outputs["audio_logits"], audio_targets, sample_mask=a_mask)
                if (a_mask is None or bool(a_mask.any()))
                else torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
            )
            aux_loss = 0.5 * (v_loss + a_loss)
            total = main_loss + self.aux_loss_weight * aux_loss
        else:
            aux_loss = torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
            total = main_loss

        return {"total": total, "main": main_loss, "aux": aux_loss}
