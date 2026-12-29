"""Training, validation, evaluation, and inference pipeline for the audio branch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from deepshield.config import AudioModelConfig, ProjectConfig, TrainingConfig
from deepshield.data.dataset import VCapAVMultimodalDataset, create_dataloader
from deepshield.data.manifest import load_manifest
from deepshield.data.remote import VCapAVRemoteClient
from deepshield.data.schema import SplitName
from deepshield.data.splitting import validate_splits
from deepshield.evaluation.classification import evaluate_binary_predictions
from deepshield.losses.classification import (
    BinaryClassificationLoss,
    compute_pos_weight_from_labels,
)
from deepshield.models.audio_encoder import build_audio_model
from deepshield.preprocessing.cache import resolve_cache_root
from deepshield.training.checkpoint import load_checkpoint
from deepshield.training.engine import run_binary_epoch
from deepshield.training.trainer import Trainer
from deepshield.utils.device import resolve_device


def audio_cnn_batch_forward(
    model: nn.Module,
    batch: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, list[str]]:
    """Forward adapter for Log-Mel spectrogram CNN."""
    log_mel = batch["log_mel"].to(device, non_blocking=True)
    audio_mask = batch["audio_mask"].to(device, non_blocking=True)
    targets = batch["audio_label"].to(device, non_blocking=True)
    sample_mask = batch["sample_valid"].to(device, non_blocking=True) & batch[
        "audio_available"
    ].to(device, non_blocking=True)
    outputs = model(log_mel, audio_mask=audio_mask)
    return outputs["logits"], targets, sample_mask, list(batch["sample_id"])


def wav2vec2_batch_forward(
    model: nn.Module,
    batch: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, list[str]]:
    """Forward adapter for optional Wav2Vec2 waveform classifier."""
    waveform = batch["waveform"].to(device, non_blocking=True)
    waveform_mask = batch["waveform_mask"].to(device, non_blocking=True)
    targets = batch["audio_label"].to(device, non_blocking=True)
    sample_mask = batch["sample_valid"].to(device, non_blocking=True) & batch[
        "audio_available"
    ].to(device, non_blocking=True)
    outputs = model(waveform, waveform_mask=waveform_mask)
    return outputs["logits"], targets, sample_mask, list(batch["sample_id"])


def train_audio_model(
    project_config: ProjectConfig,
    manifest_path: Path | str | None = None,
    cache_root: Path | str | None = None,
    audio_config: AudioModelConfig | None = None,
    training_config: TrainingConfig | None = None,
    run_name: str | None = None,
) -> dict[str, Any]:
    """Train, validate, checkpoint, and test an audio detector (`audio_cnn` or `wav2vec2`)."""
    a_cfg = audio_config or project_config.audio_model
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

    use_wav2vec2 = a_cfg.variant.strip().lower() == "wav2vec2"
    remote_client = (
        VCapAVRemoteClient(project_config.data.remote)
        if use_wav2vec2 and project_config.data.dataset_root is None
        else None
    )

    ds_train = VCapAVMultimodalDataset(
        samples=samples,
        cache_root=resolved_cache,
        preprocessing_config=project_config.preprocessing,
        split=SplitName.TRAIN,
        modality="audio",
        require_audio=True,
        include_waveform=use_wav2vec2,
        dataset_root=project_config.data.dataset_root,
        remote_client=remote_client,
    )
    ds_val = VCapAVMultimodalDataset(
        samples=samples,
        cache_root=resolved_cache,
        preprocessing_config=project_config.preprocessing,
        split=SplitName.VAL,
        modality="audio",
        require_audio=True,
        include_waveform=use_wav2vec2,
        dataset_root=project_config.data.dataset_root,
        remote_client=remote_client,
    )
    ds_test = VCapAVMultimodalDataset(
        samples=samples,
        cache_root=resolved_cache,
        preprocessing_config=project_config.preprocessing,
        split=SplitName.TEST,
        modality="audio",
        require_audio=True,
        include_waveform=use_wav2vec2,
        dataset_root=project_config.data.dataset_root,
        remote_client=remote_client,
    )

    if len(ds_train) == 0 or len(ds_val) == 0:
        raise ValueError(
            f"Insufficient cached audio samples for training/validation: "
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

    train_labels = [int(s.audio_is_synthetic) for s in ds_train.samples]
    pos_weight = (
        compute_pos_weight_from_labels(train_labels, max_weight=t_cfg.pos_weight_cap)
        if t_cfg.use_class_weights
        else 1.0
    )
    criterion = BinaryClassificationLoss(
        pos_weight=pos_weight,
        label_smoothing=t_cfg.label_smoothing,
    )

    resolved_run_name = run_name or f"audio_{a_cfg.variant}"
    model = build_audio_model(a_cfg)
    forward_fn = wav2vec2_batch_forward if use_wav2vec2 else audio_cnn_batch_forward

    trainer = Trainer(
        model=model,
        criterion=criterion,
        forward_fn=forward_fn,
        training_config=t_cfg,
        run_name=resolved_run_name,
        checkpoints_dir=project_config.paths.checkpoints_dir,
        logs_dir=project_config.paths.logs_dir,
        model_config=a_cfg.model_dump(mode="json"),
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
            "model_config": a_cfg.model_dump(mode="json"),
        },
    )

    test_report: dict[str, Any] | None = None
    if test_loader is not None:
        test_res = run_binary_epoch(
            model=trainer.model,
            dataloader=test_loader,
            criterion=criterion,
            forward_fn=forward_fn,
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
                "model_config": a_cfg.model_dump(mode="json"),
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


def predict_audio_from_checkpoint(
    checkpoint_path: Path | str,
    inputs: torch.Tensor,
    mask: torch.Tensor | None = None,
    device: str = "auto",
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Run standalone audio deepfake inference from a saved checkpoint."""
    resolved_dev = resolve_device(device)
    payload = load_checkpoint(checkpoint_path, map_location=resolved_dev)
    a_cfg = AudioModelConfig(**payload.get("model_config", {}))
    a_cfg = a_cfg.model_copy(update={"wav2vec2_pretrained": False})
    model = build_audio_model(a_cfg).to(resolved_dev)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    with torch.no_grad():
        x = inputs.to(resolved_dev)
        m = mask.to(resolved_dev) if mask is not None else None
        if a_cfg.variant.strip().lower() == "wav2vec2":
            out = model(x, waveform_mask=m)
        else:
            out = model(x, audio_mask=m)
        probs = out["probs"].reshape(-1).cpu().tolist()

    return {
        "probabilities": probs,
        "predictions": [int(p >= threshold) for p in probs],
        "variant": a_cfg.variant,
    }
