"""Training and evaluation pipeline for the audio-visual synchronization branch."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from deepshield.config import ProjectConfig, SyncModelConfig, TrainingConfig
from deepshield.data.dataset import VCapAVMultimodalDataset, create_dataloader
from deepshield.data.labels import VCapAVCategory
from deepshield.data.manifest import load_manifest
from deepshield.data.schema import SplitName
from deepshield.data.splitting import validate_splits
from deepshield.evaluation.classification import evaluate_binary_predictions
from deepshield.evaluation.metrics import compute_binary_classification_metrics
from deepshield.losses.synchronization import SynchronizationLoss
from deepshield.models.sync_encoder import AudioVisualSyncModel, shift_audio_temporally
from deepshield.preprocessing.cache import resolve_cache_root
from deepshield.training.checkpoint import load_checkpoint, save_checkpoint
from deepshield.training.trainer import build_optimizer, build_scheduler
from deepshield.utils.device import resolve_device
from deepshield.utils.logger import get_logger
from deepshield.utils.seed import set_seed

logger = get_logger(__name__)


def _run_sync_epoch(
    model: AudioVisualSyncModel,
    dataloader: Any,
    criterion: SynchronizationLoss,
    device: torch.device,
    sync_cfg: SyncModelConfig,
    rng: torch.Generator,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip_norm: float | None = 1.0,
    threshold: float = 0.5,
) -> dict[str, Any]:
    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    total_pairs = 0
    all_ids: list[str] = []
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in dataloader:
            valid = (
                batch["sample_valid"].bool()
                & batch["visual_available"].bool()
                & batch["audio_available"].bool()
            )
            if not bool(valid.any()):
                continue

            scene = batch["scene_frames"][valid].to(device, non_blocking=True)
            visual_mask = batch["visual_mask"][valid].to(device, non_blocking=True)
            log_mel = batch["log_mel"][valid].to(device, non_blocking=True)
            audio_mask = batch["audio_mask"][valid].to(device, non_blocking=True)
            kept_ids = [sid for sid, k in zip(batch["sample_id"], valid.tolist()) if k]

            bsz = scene.shape[0]
            shifts = torch.randint(
                low=sync_cfg.shift_min_frames,
                high=max(sync_cfg.shift_min_frames + 1, sync_cfg.shift_max_frames + 1),
                size=(bsz,),
                generator=rng,
            )
            shifted_mel, shifted_amask = shift_audio_temporally(log_mel, audio_mask, shifts)

            # Matching (label=1) + shifted non-matching (label=0) pairs
            pair_scene = torch.cat([scene, scene], dim=0)
            pair_vmask = torch.cat([visual_mask, visual_mask], dim=0)
            pair_mel = torch.cat([log_mel, shifted_mel], dim=0)
            pair_amask = torch.cat([audio_mask, shifted_amask], dim=0)
            targets = torch.cat(
                [
                    torch.ones((bsz,), dtype=torch.float32, device=device),
                    torch.zeros((bsz,), dtype=torch.float32, device=device),
                ],
                dim=0,
            )

            if is_train:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)

            out = model.forward_pair(
                scene_frames=pair_scene,
                log_mel=pair_mel,
                visual_mask=pair_vmask,
                audio_mask=pair_amask,
            )
            loss = criterion(
                logits=out["logits"],
                targets=targets,
                cosine_sim=out["cosine_sim"],
            )

            if is_train:
                assert optimizer is not None
                loss.backward()
                if grad_clip_norm is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

            n_pairs = targets.numel()
            total_loss += float(loss.detach().item()) * n_pairs
            total_pairs += n_pairs

            all_ids.extend([f"{sid}_sync" for sid in kept_ids] + [f"{sid}_shifted" for sid in kept_ids])
            all_targets.append(targets.detach().cpu().numpy().astype(np.int64))
            all_probs.append(out["probs"].detach().reshape(-1).cpu().numpy().astype(np.float64))

    if total_pairs == 0:
        raise RuntimeError("No valid paired audio-visual samples available for sync epoch.")

    t_np = np.concatenate(all_targets, axis=0)
    p_np = np.concatenate(all_probs, axis=0)
    mean_loss = total_loss / float(total_pairs)
    metrics = compute_binary_classification_metrics(t_np, p_np, threshold=threshold)
    metrics["loss"] = round(mean_loss, 6)
    return {
        "loss": mean_loss,
        "sample_ids": all_ids,
        "targets": t_np,
        "probs": p_np,
        "metrics": metrics,
    }


def train_sync_model(
    project_config: ProjectConfig,
    manifest_path: Path | str | None = None,
    cache_root: Path | str | None = None,
    sync_config: SyncModelConfig | None = None,
    training_config: TrainingConfig | None = None,
    only_bonafide_clips: bool = True,
    run_name: str = "sync_encoder",
) -> dict[str, Any]:
    """Train and evaluate the environmental audio-visual synchronization model independently."""
    s_cfg = sync_config or project_config.sync_model
    t_cfg = training_config or project_config.training
    set_seed(t_cfg.seed)
    device = resolve_device(t_cfg.device)

    resolved_manifest = (
        Path(manifest_path).expanduser().resolve()
        if manifest_path is not None
        else project_config.paths.manifests_dir / project_config.data.default_split_manifest_name
    )
    samples = load_manifest(resolved_manifest)
    audit = validate_splits(samples)
    if not audit.leakage_free:
        raise ValueError("Cross-split group/identity leakage detected; aborting sync training.")

    if only_bonafide_clips:
        bonafide_only = [s for s in samples if s.label == VCapAVCategory.BONAFIDE]
        has_all_splits = all(
            any(s.split == sp for s in bonafide_only)
            for sp in (SplitName.TRAIN, SplitName.VAL)
        )
        if has_all_splits:
            samples = bonafide_only
        else:
            logger.warning(
                "BONAFIDE clips unavailable in both train and val splits; using all AV-valid clips for sync pair training."
            )

    resolved_cache = (
        Path(cache_root).expanduser().resolve()
        if cache_root is not None
        else resolve_cache_root(project_config=project_config)
    )

    ds_train = VCapAVMultimodalDataset(
        samples, resolved_cache, project_config.preprocessing, split=SplitName.TRAIN, modality="audiovisual", require_audio=True
    )
    ds_val = VCapAVMultimodalDataset(
        samples, resolved_cache, project_config.preprocessing, split=SplitName.VAL, modality="audiovisual", require_audio=True
    )
    ds_test = VCapAVMultimodalDataset(
        samples, resolved_cache, project_config.preprocessing, split=SplitName.TEST, modality="audiovisual", require_audio=True
    )

    if len(ds_train) == 0 or len(ds_val) == 0:
        raise ValueError(f"Insufficient AV samples for sync training: train={len(ds_train)}, val={len(ds_val)}.")

    train_loader = create_dataloader(ds_train, batch_size=t_cfg.batch_size, shuffle=True, num_workers=t_cfg.num_workers)
    val_loader = create_dataloader(ds_val, batch_size=t_cfg.batch_size, shuffle=False, num_workers=t_cfg.num_workers)
    test_loader = (
        create_dataloader(ds_test, batch_size=t_cfg.batch_size, shuffle=False, num_workers=t_cfg.num_workers)
        if len(ds_test) > 0
        else None
    )

    model = AudioVisualSyncModel(s_cfg).to(device)
    criterion = SynchronizationLoss(contrastive_margin=s_cfg.contrastive_margin)
    optimizer = build_optimizer(model, t_cfg)
    scheduler = build_scheduler(optimizer, t_cfg)

    ckpt_path = project_config.paths.checkpoints_dir / f"{run_name}_best.pt"
    history: list[dict[str, Any]] = []
    best_score: float | None = None
    best_epoch = 0
    epochs_no_imp = 0

    train_rng = torch.Generator().manual_seed(t_cfg.seed)
    eval_rng = torch.Generator().manual_seed(t_cfg.seed + 1000)

    for epoch in range(1, t_cfg.epochs + 1):
        tr = _run_sync_epoch(
            model, train_loader, criterion, device, s_cfg, train_rng, optimizer=optimizer,
            grad_clip_norm=t_cfg.grad_clip_norm, threshold=t_cfg.decision_threshold
        )
        # Fixed eval seed per epoch keeps validation score deterministic across epochs.
        eval_rng.manual_seed(t_cfg.seed + 1000)
        va = _run_sync_epoch(
            model, val_loader, criterion, device, s_cfg, eval_rng, optimizer=None,
            threshold=t_cfg.decision_threshold
        )
        score = float(va["metrics"]["roc_auc"] if va["metrics"]["roc_auc"] is not None else -va["loss"])
        improved = best_score is None or score > (best_score + t_cfg.early_stopping_min_delta)

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(score)
            else:
                scheduler.step()

        if improved:
            best_score = score
            best_epoch = epoch
            epochs_no_imp = 0
            save_checkpoint(
                path=ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_metric=best_score,
                monitor_metric="val_sync_roc_auc",
                model_config=s_cfg.model_dump(mode="json"),
                training_config=t_cfg.model_dump(mode="json"),
                extra={"run_name": run_name},
            )
        else:
            epochs_no_imp += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": tr["loss"],
                "train_accuracy": tr["metrics"]["accuracy"],
                "val_loss": va["loss"],
                "val_accuracy": va["metrics"]["accuracy"],
                "val_f1": va["metrics"]["f1"],
                "val_roc_auc": va["metrics"]["roc_auc"],
                "is_best": improved,
            }
        )
        if epochs_no_imp >= t_cfg.early_stopping_patience:
            break

    project_config.paths.logs_dir.mkdir(parents=True, exist_ok=True)
    history_csv = project_config.paths.logs_dir / f"{run_name}_history.csv"
    pd.DataFrame(history).to_csv(history_csv, index=False)

    load_checkpoint(ckpt_path, model=model, map_location=device)
    eval_rng.manual_seed(t_cfg.seed + 1000)
    val_res = _run_sync_epoch(model, val_loader, criterion, device, s_cfg, eval_rng, optimizer=None)
    val_report = evaluate_binary_predictions(
        sample_ids=val_res["sample_ids"],
        y_true=val_res["targets"].tolist(),
        y_prob=val_res["probs"].tolist(),
        predictions_path=project_config.paths.predictions_dir / f"{run_name}_val.csv",
        report_path=project_config.paths.reports_dir / f"{run_name}_val_eval.json",
        metadata={
            "run_name": run_name,
            "best_epoch": best_epoch,
            "note": "Synchronization mismatch is an auxiliary consistency cue, not standalone proof of manipulation.",
        },
    )

    test_report: dict[str, Any] | None = None
    if test_loader is not None:
        eval_rng.manual_seed(t_cfg.seed + 2000)
        test_res = _run_sync_epoch(model, test_loader, criterion, device, s_cfg, eval_rng, optimizer=None)
        test_report = evaluate_binary_predictions(
            sample_ids=test_res["sample_ids"],
            y_true=test_res["targets"].tolist(),
            y_prob=test_res["probs"].tolist(),
            predictions_path=project_config.paths.predictions_dir / f"{run_name}_test.csv",
            report_path=project_config.paths.reports_dir / f"{run_name}_test_eval.json",
            metadata={
                "run_name": run_name,
                "best_epoch": best_epoch,
                "note": "Synchronization mismatch is an auxiliary consistency cue, not standalone proof of manipulation.",
            },
        )

    return {
        "run_name": run_name,
        "best_epoch": best_epoch,
        "best_metric_value": best_score,
        "checkpoint_path": str(ckpt_path),
        "history_csv_path": str(history_csv),
        "val_metrics": val_report["metrics"],
        "test_metrics": test_report["metrics"] if test_report else None,
    }
