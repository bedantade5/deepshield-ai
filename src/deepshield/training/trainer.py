"""Reusable trainer with optimizer, scheduler, early stopping, and checkpointing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from deepshield.config import TrainingConfig
from deepshield.training.checkpoint import load_checkpoint, save_checkpoint
from deepshield.training.engine import BatchForwardFn, EpochResult, run_binary_epoch
from deepshield.utils.device import resolve_device
from deepshield.utils.logger import get_logger
from deepshield.utils.seed import set_seed

logger = get_logger(__name__)


@dataclass
class TrainingSummary:
    """Artifacts and metrics produced by `Trainer.fit()`."""

    run_name: str
    best_epoch: int
    best_metric_name: str
    best_metric_value: float
    checkpoint_path: Path
    history_csv_path: Path
    history: list[dict[str, Any]]
    val_result: EpochResult


def build_optimizer(model: nn.Module, cfg: TrainingConfig) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("Model has no trainable parameters.")
    name = cfg.optimizer.strip().lower()
    if name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    if name == "adam":
        return torch.optim.Adam(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    if name == "sgd":
        return torch.optim.SGD(
            params, lr=cfg.learning_rate, momentum=0.9, weight_decay=cfg.weight_decay
        )
    raise ValueError(f"Unsupported optimizer: {cfg.optimizer!r}")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: TrainingConfig,
) -> Any:
    name = cfg.scheduler.strip().lower()
    if name == "none":
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, cfg.epochs), eta_min=cfg.min_lr
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=cfg.scheduler_step_size, gamma=cfg.scheduler_gamma
        )
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=cfg.monitor_mode,
            factor=cfg.scheduler_gamma,
            patience=max(1, cfg.early_stopping_patience // 2),
            min_lr=cfg.min_lr,
        )
    raise ValueError(f"Unsupported scheduler: {cfg.scheduler!r}")


class Trainer:
    """Configurable training loop manager with validation selection & early stopping."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        forward_fn: BatchForwardFn,
        training_config: TrainingConfig,
        run_name: str,
        checkpoints_dir: Path | str,
        logs_dir: Path | str,
        model_config: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = training_config
        set_seed(self.cfg.seed)
        self.device = resolve_device(self.cfg.device)
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.forward_fn = forward_fn
        self.run_name = run_name
        self.model_config = model_config or {}

        self.checkpoints_dir = Path(checkpoints_dir).expanduser().resolve()
        self.logs_dir = Path(logs_dir).expanduser().resolve()
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        self.optimizer = build_optimizer(self.model, self.cfg)
        self.scheduler = build_scheduler(self.optimizer, self.cfg)
        self.amp_enabled = bool(self.cfg.use_amp and self.device.type == "cuda")
        self.scaler = (
            torch.amp.GradScaler("cuda", enabled=True) if self.amp_enabled else None
        )

    def _extract_monitor(self, val_metrics: dict[str, Any]) -> tuple[str, float]:
        key = self.cfg.monitor_metric
        short_key = key[4:] if key.startswith("val_") else key
        val = val_metrics.get(short_key)
        if val is not None:
            return key, float(val)
        # Safe fallback when e.g. ROC-AUC is undefined on a single-class tiny val set.
        fallback_val = val_metrics.get("balanced_accuracy")
        if fallback_val is not None and self.cfg.monitor_mode == "max":
            return "val_balanced_accuracy", float(fallback_val)
        return "val_loss", float(val_metrics["loss"])

    def _is_improved(self, current: float, best: float | None, mode: str) -> bool:
        if best is None:
            return True
        if mode == "min":
            return current < (best - self.cfg.early_stopping_min_delta)
        return current > (best + self.cfg.early_stopping_min_delta)

    def fit(
        self,
        train_loader: DataLoader[dict[str, Any]],
        val_loader: DataLoader[dict[str, Any]],
    ) -> TrainingSummary:
        """Train model, monitor validation performance, save best checkpoint, and log history."""
        best_ckpt_path = self.checkpoints_dir / f"{self.run_name}_best.pt"
        history: list[dict[str, Any]] = []

        best_score: float | None = None
        best_epoch = 0
        best_metric_name = self.cfg.monitor_metric
        epochs_without_improve = 0

        for epoch in range(1, self.cfg.epochs + 1):
            train_res = run_binary_epoch(
                model=self.model,
                dataloader=train_loader,
                criterion=self.criterion,
                forward_fn=self.forward_fn,
                device=self.device,
                optimizer=self.optimizer,
                grad_clip_norm=self.cfg.grad_clip_norm,
                use_amp=self.cfg.use_amp,
                scaler=self.scaler,
                threshold=self.cfg.decision_threshold,
            )
            val_res = run_binary_epoch(
                model=self.model,
                dataloader=val_loader,
                criterion=self.criterion,
                forward_fn=self.forward_fn,
                device=self.device,
                optimizer=None,
                use_amp=self.cfg.use_amp,
                threshold=self.cfg.decision_threshold,
            )

            resolved_metric_name, current_score = self._extract_monitor(val_res.metrics)
            resolved_mode = (
                "min" if resolved_metric_name == "val_loss" else self.cfg.monitor_mode
            )
            if resolved_metric_name != best_metric_name and best_score is None:
                best_metric_name = resolved_metric_name

            current_lr = float(self.optimizer.param_groups[0]["lr"])
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(current_score)
                else:
                    self.scheduler.step()

            improved = self._is_improved(current_score, best_score, resolved_mode)
            if improved:
                best_score = current_score
                best_epoch = epoch
                best_metric_name = resolved_metric_name
                epochs_without_improve = 0
                save_checkpoint(
                    path=best_ckpt_path,
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    epoch=epoch,
                    best_metric=best_score,
                    monitor_metric=best_metric_name,
                    model_config=self.model_config,
                    training_config=self.cfg.model_dump(mode="json"),
                    extra={"run_name": self.run_name},
                )
            else:
                epochs_without_improve += 1

            row: dict[str, Any] = {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": train_res.metrics["loss"],
                "train_accuracy": train_res.metrics["accuracy"],
                "train_f1": train_res.metrics["f1"],
                "train_roc_auc": train_res.metrics["roc_auc"],
                "val_loss": val_res.metrics["loss"],
                "val_accuracy": val_res.metrics["accuracy"],
                "val_balanced_accuracy": val_res.metrics["balanced_accuracy"],
                "val_f1": val_res.metrics["f1"],
                "val_macro_f1": val_res.metrics["macro_f1"],
                "val_roc_auc": val_res.metrics["roc_auc"],
                "val_pr_auc": val_res.metrics["pr_auc"],
                "is_best": improved,
            }
            history.append(row)

            logger.info(
                "[%s] Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_bal_acc=%.4f | val_roc_auc=%s%s",
                self.run_name,
                epoch,
                self.cfg.epochs,
                train_res.loss,
                val_res.loss,
                val_res.metrics["balanced_accuracy"],
                val_res.metrics["roc_auc"],
                " [BEST]" if improved else "",
            )

            if epochs_without_improve >= self.cfg.early_stopping_patience:
                logger.info(
                    "[%s] Early stopping triggered after %d epochs without improvement.",
                    self.run_name,
                    epochs_without_improve,
                )
                break

        history_csv = self.logs_dir / f"{self.run_name}_history.csv"
        history_json = self.logs_dir / f"{self.run_name}_history.json"
        pd.DataFrame(history).to_csv(history_csv, index=False)
        history_json.write_text(json.dumps(history, indent=2), encoding="utf-8")

        # Restore best checkpoint weights for downstream evaluation.
        load_checkpoint(best_ckpt_path, model=self.model, map_location=self.device)
        best_val_res = run_binary_epoch(
            model=self.model,
            dataloader=val_loader,
            criterion=self.criterion,
            forward_fn=self.forward_fn,
            device=self.device,
            optimizer=None,
            use_amp=self.cfg.use_amp,
            threshold=self.cfg.decision_threshold,
        )

        return TrainingSummary(
            run_name=self.run_name,
            best_epoch=best_epoch,
            best_metric_name=best_metric_name,
            best_metric_value=float(best_score if best_score is not None else 0.0),
            checkpoint_path=best_ckpt_path,
            history_csv_path=history_csv,
            history=history,
            val_result=best_val_res,
        )
