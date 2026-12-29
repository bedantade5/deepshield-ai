"""Training, validation, evaluation, and inference pipeline for the visual branch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from deepshield.config import ProjectConfig, TrainingConfig, VisualModelConfig
from deepshield.data.dataset import VCapAVMultimodalDataset, create_dataloader
from deepshield.data.manifest import load_manifest
from deepshield.data.schema import SplitName
from deepshield.data.splitting import validate_splits
from deepshield.evaluation.classification import (
    compare_binary_models,
    evaluate_binary_predictions,
)
from deepshield.losses.classification import (
    BinaryClassificationLoss,
    compute_pos_weight_from_labels,
)
from deepshield.models.visual_temporal import build_visual_model
from deepshield.preprocessing.cache import resolve_cache_root
from deepshield.training.checkpoint import load_checkpoint
from deepshield.training.engine import run_binary_epoch
from deepshield.training.trainer import Trainer
from deepshield.utils.device import resolve_device
from deepshield.utils.logger import get_logger

logger = get_logger(__name__)


def visual_batch_forward(
    model: nn.Module,
    batch: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, list[str]]:
    """Forward adapter extracting scene tensors, masks, and binary visual labels."""
    scene_frames = batch["scene_frames"].to(device, non_blocking=True)
    visual_mask = batch["visual_mask"].to(device, non_blocking=True)
    targets = batch["visual_label"].to(device, non_blocking=True)
    sample_mask = batch["sample_valid"].to(device, non_blocking=True) & batch[
        "visual_available"
    ].to(device, non_blocking=True)
    outputs = model(scene_frames, visual_mask=visual_mask)
    return outputs["logits"], targets, sample_mask, list(batch["sample_id"])


def train_visual_model(
    project_config: ProjectConfig,
    manifest_path: Path | str | None = None,
    cache_root: Path | str | None = None,
    visual_config: VisualModelConfig | None = None,
    training_config: TrainingConfig | None = None,
    run_name: str | None = None,
) -> dict[str, Any]:
    """Train, validate, checkpoint, and test a visual detector (`frame_cnn` or `cnn_gru`)."""
    v_cfg = visual_config or project_config.visual_model
    t_cfg = training_config or project_config.training

    resolved_manifest = (
        Path(manifest_path).expanduser().resolve()
        if manifest_path is not None
        else project_config.paths.manifests_dir / project_config.data.default_split_manifest_name
    )
    samples = load_manifest(resolved_manifest)
    audit = validate_splits(samples)
    if not audit.leakage_free:
        raise ValueError(
            "Cross-split group/identity leakage detected in manifest; aborting training."
        )

    resolved_cache = (
        Path(cache_root).expanduser().resolve()
        if cache_root is not None
        else resolve_cache_root(project_config=project_config)
    )

    ds_train = VCapAVMultimodalDataset(
        samples=samples,
        cache_root=resolved_cache,
        preprocessing_config=project_config.preprocessing,
        split=SplitName.TRAIN,
        modality="visual",
    )
    ds_val = VCapAVMultimodalDataset(
        samples=samples,
        cache_root=resolved_cache,
        preprocessing_config=project_config.preprocessing,
        split=SplitName.VAL,
        modality="visual",
    )
    ds_test = VCapAVMultimodalDataset(
        samples=samples,
        cache_root=resolved_cache,
        preprocessing_config=project_config.preprocessing,
        split=SplitName.TEST,
        modality="visual",
    )

    if len(ds_train) == 0 or len(ds_val) == 0:
        raise ValueError(
            f"Insufficient cached visual samples for training/validation: "
            f"train={len(ds_train)}, val={len(ds_val)}."
        )

    train_loader = create_dataloader(
        ds_train, batch_size=t_cfg.batch_size, shuffle=True, num_workers=t_cfg.num_workers
    )
    val_loader = create_dataloader(
        ds_val, batch_size=t_cfg.batch_size, shuffle=False, num_workers=t_cfg.num_workers
    )
    test_loader = (
        create_dataloader(
            ds_test, batch_size=t_cfg.batch_size, shuffle=False, num_workers=t_cfg.num_workers
        )
        if len(ds_test) > 0
        else None
    )

    train_labels = [int(s.video_is_synthetic) for s in ds_train.samples]
    pos_weight = (
        compute_pos_weight_from_labels(train_labels, max_weight=t_cfg.pos_weight_cap)
        if t_cfg.use_class_weights
        else 1.0
    )
    criterion = BinaryClassificationLoss(
        pos_weight=pos_weight,
        label_smoothing=t_cfg.label_smoothing,
    )

    resolved_run_name = run_name or f"visual_{v_cfg.variant}_{v_cfg.backbone}"
    model = build_visual_model(v_cfg)

    trainer = Trainer(
        model=model,
        criterion=criterion,
        forward_fn=visual_batch_forward,
        training_config=t_cfg,
        run_name=resolved_run_name,
        checkpoints_dir=project_config.paths.checkpoints_dir,
        logs_dir=project_config.paths.logs_dir,
        model_config=v_cfg.model_dump(mode="json"),
    )
    summary = trainer.fit(train_loader, val_loader)

    val_report = evaluate_binary_predictions(
        sample_ids=summary.val_result.sample_ids,
        y_true=summary.val_result.targets.tolist(),
        y_prob=summary.val_result.probs.tolist(),
        threshold=t_cfg.decision_threshold,
        predictions_path=project_config.paths.predictions_dir / f"{resolved_run_name}_val.csv",
        report_path=project_config.paths.reports_dir / f"{resolved_run_name}_val_eval.json",
        metadata={
            "run_name": resolved_run_name,
            "split": "val",
            "best_epoch": summary.best_epoch,
            "pos_weight": pos_weight,
            "model_config": v_cfg.model_dump(mode="json"),
        },
    )

    test_report: dict[str, Any] | None = None
    if test_loader is not None:
        test_res = run_binary_epoch(
            model=trainer.model,
            dataloader=test_loader,
            criterion=criterion,
            forward_fn=visual_batch_forward,
            device=trainer.device,
            optimizer=None,
            use_amp=t_cfg.use_amp,
            threshold=t_cfg.decision_threshold,
        )
        test_report = evaluate_binary_predictions(
            sample_ids=test_res.sample_ids,
            y_true=test_res.targets.tolist(),
            y_prob=test_res.probs.tolist(),
            threshold=t_cfg.decision_threshold,
            predictions_path=project_config.paths.predictions_dir / f"{resolved_run_name}_test.csv",
            report_path=project_config.paths.reports_dir / f"{resolved_run_name}_test_eval.json",
            metadata={
                "run_name": resolved_run_name,
                "split": "test",
                "best_epoch": summary.best_epoch,
                "checkpoint_path": str(summary.checkpoint_path),
                "model_config": v_cfg.model_dump(mode="json"),
            },
        )

    return {
        "run_name": resolved_run_name,
        "best_epoch": summary.best_epoch,
        "best_metric_name": summary.best_metric_name,
        "best_metric_value": summary.best_metric_value,
        "checkpoint_path": str(summary.checkpoint_path),
        "history_csv_path": str(summary.history_csv_path),
        "pos_weight": pos_weight,
        "val_metrics": val_report["metrics"],
        "test_metrics": test_report["metrics"] if test_report else None,
    }


def compare_visual_frame_vs_temporal(
    project_config: ProjectConfig,
    manifest_path: Path | str | None = None,
    cache_root: Path | str | None = None,
    base_visual_config: VisualModelConfig | None = None,
    training_config: TrainingConfig | None = None,
) -> dict[str, Any]:
    """Train and compare frame-level CNN against CNN + GRU on identical splits."""
    base_v = base_visual_config or project_config.visual_model
    frame_cfg = base_v.model_copy(update={"variant": "frame_cnn"})
    gru_cfg = base_v.model_copy(update={"variant": "cnn_gru"})

    frame_res = train_visual_model(
        project_config=project_config,
        manifest_path=manifest_path,
        cache_root=cache_root,
        visual_config=frame_cfg,
        training_config=training_config,
        run_name=f"visual_frame_cnn_{frame_cfg.backbone}",
    )
    gru_res = train_visual_model(
        project_config=project_config,
        manifest_path=manifest_path,
        cache_root=cache_root,
        visual_config=gru_cfg,
        training_config=training_config,
        run_name=f"visual_cnn_gru_{gru_cfg.backbone}",
    )

    metrics_map = {
        "frame_cnn": frame_res["test_metrics"] or frame_res["val_metrics"],
        "cnn_gru": gru_res["test_metrics"] or gru_res["val_metrics"],
    }
    comparison = compare_binary_models(
        metrics_map,
        output_path=project_config.paths.reports_dir / "visual_comparison.json",
    )
    return {
        "frame_cnn": frame_res,
        "cnn_gru": gru_res,
        "comparison": comparison["comparison"],
    }


def predict_visual_from_checkpoint(
    checkpoint_path: Path | str,
    scene_frames: torch.Tensor,
    visual_mask: torch.Tensor | None = None,
    device: str = "auto",
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Run standalone visual synthetic-scene inference from a saved checkpoint."""
    resolved_dev = resolve_device(device)
    payload = load_checkpoint(checkpoint_path, map_location=resolved_dev)
    v_cfg = VisualModelConfig(**payload.get("model_config", {}))
    # Never attempt external pretrained download when restoring saved weights.
    v_cfg = v_cfg.model_copy(update={"pretrained": False})
    model = build_visual_model(v_cfg).to(resolved_dev)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    with torch.no_grad():
        frames = scene_frames.to(resolved_dev)
        mask = visual_mask.to(resolved_dev) if visual_mask is not None else None
        out = model(frames, visual_mask=mask)
        probs = out["probs"].reshape(-1).cpu().tolist()

    return {
        "probabilities": probs,
        "predictions": [int(p >= threshold) for p in probs],
        "variant": v_cfg.variant,
        "backbone": v_cfg.backbone,
    }
