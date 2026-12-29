"""Training, validation, and evaluation pipeline for VCapAV multimodal fusion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from deepshield.config import (
    AudioModelConfig,
    FusionModelConfig,
    ProjectConfig,
    SyncModelConfig,
    TrainingConfig,
    VisualModelConfig,
)
from deepshield.data.dataset import VCapAVMultimodalDataset, create_dataloader
from deepshield.data.labels import VCapAVCategory
from deepshield.data.manifest import load_manifest
from deepshield.data.schema import SplitName
from deepshield.data.splitting import validate_splits
from deepshield.evaluation.calibration import compute_calibration_metrics
from deepshield.evaluation.classification import evaluate_multiclass_predictions
from deepshield.evaluation.metrics import compute_multiclass_classification_metrics
from deepshield.losses.classification import (
    compute_class_weights_from_labels,
    compute_pos_weight_from_labels,
)
from deepshield.losses.multitask import MultitaskFusionLoss
from deepshield.models.multitask_model import MultitaskMultimodalModel
from deepshield.preprocessing.cache import resolve_cache_root
from deepshield.training.checkpoint import load_checkpoint, save_checkpoint
from deepshield.training.trainer import build_optimizer, build_scheduler
from deepshield.utils.device import resolve_device
from deepshield.utils.seed import set_seed


def run_multitask_epoch(
    model: MultitaskMultimodalModel,
    dataloader: Any,
    criterion: MultitaskFusionLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip_norm: float | None = 1.0,
) -> dict[str, Any]:
    """Run one training or evaluation epoch for VCapAV multitask fusion."""
    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    total_count = 0

    all_ids: list[str] = []
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_vis_probs: list[np.ndarray] = []
    all_aud_probs: list[np.ndarray] = []
    all_sync_probs: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in dataloader:
            sample_mask = batch["sample_valid"].to(device, non_blocking=True)
            if not bool(sample_mask.any()):
                continue

            scene_frames = batch["scene_frames"].to(device, non_blocking=True)
            log_mel = batch["log_mel"].to(device, non_blocking=True)
            visual_mask = batch["visual_mask"].to(device, non_blocking=True)
            audio_mask = batch["audio_mask"].to(device, non_blocking=True)
            quality_vector = batch["quality_vector"].to(device, non_blocking=True)
            visual_available = batch["visual_available"].to(device, non_blocking=True)
            audio_available = batch["audio_available"].to(device, non_blocking=True)
            win_f_idx = batch["window_frame_indices"].to(device, non_blocking=True)
            win_mel_b = batch["window_mel_bounds"].to(device, non_blocking=True)
            win_valid = batch["window_valid_mask"].to(device, non_blocking=True)

            targets = batch["label"].to(device, non_blocking=True)
            vis_targets = batch["visual_label"].to(device, non_blocking=True)
            aud_targets = batch["audio_label"].to(device, non_blocking=True)

            if is_train:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)

            outputs = model(
                scene_frames=scene_frames,
                log_mel=log_mel,
                visual_mask=visual_mask,
                audio_mask=audio_mask,
                quality_vector=quality_vector,
                visual_available=visual_available,
                audio_available=audio_available,
                window_frame_indices=win_f_idx,
                window_mel_bounds=win_mel_b,
                window_valid_mask=win_valid,
            )
            losses = criterion(
                outputs=outputs,
                targets=targets,
                visual_targets=vis_targets,
                audio_targets=aud_targets,
                sample_mask=sample_mask,
                visual_available=visual_available,
                audio_available=audio_available,
            )

            if is_train:
                assert optimizer is not None
                losses["total"].backward()
                if grad_clip_norm is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

            m_bool = sample_mask.detach().reshape(-1).bool()
            n_valid = int(m_bool.sum().item())
            total_loss += float(losses["total"].detach().item()) * n_valid
            total_count += n_valid

            kept_ids = [sid for sid, keep in zip(batch["sample_id"], m_bool.cpu().tolist()) if keep]
            all_ids.extend(kept_ids)
            all_targets.append(targets.detach()[m_bool].cpu().numpy().astype(np.int64))
            all_probs.append(outputs["probs"].detach()[m_bool].cpu().numpy().astype(np.float64))
            all_vis_probs.append(
                outputs["visual_probs"].detach()[m_bool].reshape(-1).cpu().numpy().astype(np.float64)
            )
            all_aud_probs.append(
                outputs["audio_probs"].detach()[m_bool].reshape(-1).cpu().numpy().astype(np.float64)
            )
            all_sync_probs.append(
                outputs["sync_probs"].detach()[m_bool].reshape(-1).cpu().numpy().astype(np.float64)
            )
            all_weights.append(
                outputs["modality_weights"].detach()[m_bool].cpu().numpy().astype(np.float64)
            )

    if total_count == 0:
        raise RuntimeError("No valid samples encountered during fusion epoch.")

    t_np = np.concatenate(all_targets, axis=0)
    p_np = np.concatenate(all_probs, axis=0)
    vp_np = np.concatenate(all_vis_probs, axis=0)
    ap_np = np.concatenate(all_aud_probs, axis=0)
    sp_np = np.concatenate(all_sync_probs, axis=0)
    w_np = np.concatenate(all_weights, axis=0)

    mean_loss = total_loss / float(total_count)
    class_names = [c.value for c in VCapAVCategory][: p_np.shape[1]]
    metrics = compute_multiclass_classification_metrics(
        y_true=t_np,
        y_probs=p_np,
        class_names=class_names,
    )
    metrics["loss"] = round(mean_loss, 6)

    return {
        "loss": mean_loss,
        "sample_ids": all_ids,
        "targets": t_np,
        "probs": p_np,
        "visual_probs": vp_np,
        "audio_probs": ap_np,
        "sync_probs": sp_np,
        "modality_weights": w_np,
        "metrics": metrics,
    }


def train_fusion_model(
    project_config: ProjectConfig,
    manifest_path: Path | str | None = None,
    cache_root: Path | str | None = None,
    visual_config: VisualModelConfig | None = None,
    audio_config: AudioModelConfig | None = None,
    sync_config: SyncModelConfig | None = None,
    fusion_config: FusionModelConfig | None = None,
    training_config: TrainingConfig | None = None,
    visual_checkpoint: Path | str | None = None,
    audio_checkpoint: Path | str | None = None,
    sync_checkpoint: Path | str | None = None,
    run_name: str | None = None,
) -> dict[str, Any]:
    """Train, validate, checkpoint, and evaluate a VCapAV multimodal fusion model."""
    v_cfg = visual_config or project_config.visual_model
    a_cfg = audio_config or project_config.audio_model
    s_cfg = sync_config or project_config.sync_model
    f_cfg = fusion_config or project_config.fusion_model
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
        raise ValueError("Cross-split group/identity leakage detected; aborting fusion training.")

    resolved_cache = (
        Path(cache_root).expanduser().resolve()
        if cache_root is not None
        else resolve_cache_root(project_config=project_config)
    )

    ds_train = VCapAVMultimodalDataset(
        samples, resolved_cache, project_config.preprocessing, split=SplitName.TRAIN, modality="audiovisual"
    )
    ds_val = VCapAVMultimodalDataset(
        samples, resolved_cache, project_config.preprocessing, split=SplitName.VAL, modality="audiovisual"
    )
    ds_test = VCapAVMultimodalDataset(
        samples, resolved_cache, project_config.preprocessing, split=SplitName.TEST, modality="audiovisual"
    )

    if len(ds_train) == 0 or len(ds_val) == 0:
        raise ValueError(f"Insufficient cached samples for fusion training: train={len(ds_train)}, val={len(ds_val)}.")

    train_loader = create_dataloader(ds_train, batch_size=t_cfg.batch_size, shuffle=True, num_workers=t_cfg.num_workers)
    val_loader = create_dataloader(ds_val, batch_size=t_cfg.batch_size, shuffle=False, num_workers=t_cfg.num_workers)
    test_loader = (
        create_dataloader(ds_test, batch_size=t_cfg.batch_size, shuffle=False, num_workers=t_cfg.num_workers)
        if len(ds_test) > 0
        else None
    )

    model = MultitaskMultimodalModel(
        visual_config=v_cfg,
        audio_config=a_cfg,
        sync_config=s_cfg,
        fusion_config=f_cfg,
    ).to(device)
    model.load_pretrained_branches(
        visual_checkpoint=visual_checkpoint,
        audio_checkpoint=audio_checkpoint,
        sync_checkpoint=sync_checkpoint,
        map_location=device,
    )

    train_y = [s.label_id for s in ds_train.samples]
    train_v = [int(s.video_is_synthetic) for s in ds_train.samples]
    train_a = [int(s.audio_is_synthetic) for s in ds_train.samples]

    class_weights = (
        compute_class_weights_from_labels(train_y, num_classes=f_cfg.num_classes, max_weight=t_cfg.pos_weight_cap)
        if t_cfg.use_class_weights
        else None
    )
    vis_pw = compute_pos_weight_from_labels(train_v, max_weight=t_cfg.pos_weight_cap) if t_cfg.use_class_weights else 1.0
    aud_pw = compute_pos_weight_from_labels(train_a, max_weight=t_cfg.pos_weight_cap) if t_cfg.use_class_weights else 1.0

    criterion = MultitaskFusionLoss(
        class_weights=class_weights,
        visual_pos_weight=vis_pw,
        audio_pos_weight=aud_pw,
        aux_loss_weight=f_cfg.aux_loss_weight,
        label_smoothing=t_cfg.label_smoothing,
    ).to(device)

    optimizer = build_optimizer(model, t_cfg)
    scheduler = build_scheduler(optimizer, t_cfg)

    resolved_run = run_name or f"fusion_{f_cfg.fusion_type}"
    ckpt_path = project_config.paths.checkpoints_dir / f"{resolved_run}_best.pt"
    history: list[dict[str, Any]] = []
    best_score: float | None = None
    best_epoch = 0
    epochs_no_imp = 0

    for epoch in range(1, t_cfg.epochs + 1):
        tr = run_multitask_epoch(
            model, train_loader, criterion, device, optimizer=optimizer, grad_clip_norm=t_cfg.grad_clip_norm
        )
        va = run_multitask_epoch(model, val_loader, criterion, device, optimizer=None)

        monitor_key = t_cfg.monitor_metric[4:] if t_cfg.monitor_metric.startswith("val_") else t_cfg.monitor_metric
        raw_val = va["metrics"].get(monitor_key)
        score = float(raw_val if raw_val is not None else va["metrics"]["macro_f1"])

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(score)
            else:
                scheduler.step()

        improved = best_score is None or score > (best_score + t_cfg.early_stopping_min_delta)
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
                monitor_metric=t_cfg.monitor_metric,
                model_config={
                    "visual": v_cfg.model_dump(mode="json"),
                    "audio": a_cfg.model_dump(mode="json"),
                    "sync": s_cfg.model_dump(mode="json"),
                    "fusion": f_cfg.model_dump(mode="json"),
                },
                training_config=t_cfg.model_dump(mode="json"),
                extra={"run_name": resolved_run},
            )
        else:
            epochs_no_imp += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": tr["loss"],
                "train_accuracy": tr["metrics"]["accuracy"],
                "train_macro_f1": tr["metrics"]["macro_f1"],
                "val_loss": va["loss"],
                "val_accuracy": va["metrics"]["accuracy"],
                "val_balanced_accuracy": va["metrics"]["balanced_accuracy"],
                "val_macro_f1": va["metrics"]["macro_f1"],
                "val_roc_auc_ovr_macro": va["metrics"]["roc_auc_ovr_macro"],
                "is_best": improved,
            }
        )
        if epochs_no_imp >= t_cfg.early_stopping_patience:
            break

    project_config.paths.logs_dir.mkdir(parents=True, exist_ok=True)
    history_csv = project_config.paths.logs_dir / f"{resolved_run}_history.csv"
    pd.DataFrame(history).to_csv(history_csv, index=False)

    load_checkpoint(ckpt_path, model=model, map_location=device)
    val_res = run_multitask_epoch(model, val_loader, criterion, device, optimizer=None)
    val_cal = compute_calibration_metrics(val_res["targets"], val_res["probs"])
    val_report = evaluate_multiclass_predictions(
        sample_ids=val_res["sample_ids"],
        y_true=val_res["targets"].tolist(),
        y_probs=val_res["probs"],
        visual_probs=val_res["visual_probs"].tolist(),
        audio_probs=val_res["audio_probs"].tolist(),
        sync_probs=val_res["sync_probs"].tolist(),
        modality_weights=val_res["modality_weights"],
        predictions_path=project_config.paths.predictions_dir / f"{resolved_run}_val.csv",
        report_path=project_config.paths.reports_dir / f"{resolved_run}_val_eval.json",
        metadata={"run_name": resolved_run, "best_epoch": best_epoch, "calibration": val_cal},
    )

    test_report: dict[str, Any] | None = None
    test_cal: dict[str, Any] | None = None
    test_res: dict[str, Any] | None = None
    if test_loader is not None:
        test_res = run_multitask_epoch(model, test_loader, criterion, device, optimizer=None)
        test_cal = compute_calibration_metrics(test_res["targets"], test_res["probs"])
        test_report = evaluate_multiclass_predictions(
            sample_ids=test_res["sample_ids"],
            y_true=test_res["targets"].tolist(),
            y_probs=test_res["probs"],
            visual_probs=test_res["visual_probs"].tolist(),
            audio_probs=test_res["audio_probs"].tolist(),
            sync_probs=test_res["sync_probs"].tolist(),
            modality_weights=test_res["modality_weights"],
            predictions_path=project_config.paths.predictions_dir / f"{resolved_run}_test.csv",
            report_path=project_config.paths.reports_dir / f"{resolved_run}_test_eval.json",
            metadata={
                "run_name": resolved_run,
                "best_epoch": best_epoch,
                "calibration": test_cal,
                "fusion_config": f_cfg.model_dump(mode="json"),
            },
        )

    return {
        "run_name": resolved_run,
        "fusion_type": f_cfg.fusion_type,
        "best_epoch": best_epoch,
        "best_metric_value": best_score,
        "checkpoint_path": str(ckpt_path),
        "history_csv_path": str(history_csv),
        "val_metrics": val_report["metrics"],
        "val_calibration": val_cal,
        "test_metrics": test_report["metrics"] if test_report else None,
        "test_auxiliary_metrics": test_report["auxiliary_metrics"] if test_report else None,
        "test_calibration": test_cal,
        "mean_modality_weights": (
            np.mean(test_res["modality_weights"], axis=0).round(4).tolist()
            if test_res is not None
            else np.mean(val_res["modality_weights"], axis=0).round(4).tolist()
        ),
    }
