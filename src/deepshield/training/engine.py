"""Reusable epoch-level training and evaluation engine for binary models."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from deepshield.evaluation.metrics import compute_binary_classification_metrics

BatchForwardFn = Callable[
    [nn.Module, dict[str, Any], torch.device],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, list[str]],
]


@dataclass
class EpochResult:
    """Outputs and computed metrics from one train or eval epoch."""

    loss: float
    sample_ids: list[str]
    targets: np.ndarray
    probs: np.ndarray
    metrics: dict[str, Any]


def run_binary_epoch(
    model: nn.Module,
    dataloader: DataLoader[dict[str, Any]],
    criterion: nn.Module,
    forward_fn: BatchForwardFn,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip_norm: float | None = 1.0,
    use_amp: bool = False,
    scaler: torch.amp.GradScaler | None = None,
    threshold: float = 0.5,
) -> EpochResult:
    """Run one training or evaluation epoch over `dataloader`."""
    is_train = optimizer is not None
    model.train(mode=is_train)

    amp_enabled = bool(use_amp and device.type == "cuda")
    total_loss = 0.0
    total_count = 0

    all_ids: list[str] = []
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in dataloader:
            if is_train:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits, targets, sample_mask, batch_ids = forward_fn(model, batch, device)
                if sample_mask is not None and not bool(sample_mask.any()):
                    continue
                loss = criterion(logits, targets, sample_mask=sample_mask)

            if is_train:
                assert optimizer is not None
                if scaler is not None and amp_enabled:
                    scaler.scale(loss).backward()
                    if grad_clip_norm is not None:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if grad_clip_norm is not None:
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    optimizer.step()

            probs = torch.sigmoid(logits.detach().reshape(-1))
            t_flat = targets.detach().reshape(-1)
            if sample_mask is not None:
                m_bool = sample_mask.detach().reshape(-1).bool()
                probs = probs[m_bool]
                t_flat = t_flat[m_bool]
                kept_ids = [sid for sid, keep in zip(batch_ids, m_bool.cpu().tolist()) if keep]
            else:
                kept_ids = list(batch_ids)

            n_valid = int(t_flat.numel())
            total_loss += float(loss.detach().item()) * n_valid
            total_count += n_valid

            all_ids.extend(kept_ids)
            all_targets.append(t_flat.cpu().numpy().astype(np.int64))
            all_probs.append(probs.cpu().numpy().astype(np.float64))

    if total_count == 0:
        raise RuntimeError("No valid samples encountered during epoch.")

    targets_np = np.concatenate(all_targets, axis=0)
    probs_np = np.concatenate(all_probs, axis=0)
    mean_loss = total_loss / float(total_count)
    metrics = compute_binary_classification_metrics(
        y_true=targets_np,
        y_prob=probs_np,
        threshold=threshold,
    )
    metrics["loss"] = round(mean_loss, 6)

    return EpochResult(
        loss=mean_loss,
        sample_ids=all_ids,
        targets=targets_np,
        probs=probs_np,
        metrics=metrics,
    )
