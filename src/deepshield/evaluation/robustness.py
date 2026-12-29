"""Controlled test-time robustness experiments for compression, blur, noise, and desync."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from deepshield.config import ExperimentConfig
from deepshield.data.labels import VCapAVCategory
from deepshield.evaluation.metrics import compute_multiclass_classification_metrics
from deepshield.models.multitask_model import MultitaskMultimodalModel
from deepshield.models.sync_encoder import shift_audio_temporally


def apply_video_compression(
    frames: torch.Tensor,
    quality_vector: torch.Tensor,
    jpeg_quality: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate video compression artifacts via JPEG re-encoding on RGB `[B, T, 3, H, W]`."""
    out = frames.clone()
    bsz, n_t = out.shape[:2]
    arr_np = (out.detach().cpu().clamp(0.0, 1.0).permute(0, 1, 3, 4, 2).numpy() * 255.0).astype(
        np.uint8
    )
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(max(5, min(100, jpeg_quality)))]

    for b in range(bsz):
        for t in range(n_t):
            bgr = cv2.cvtColor(arr_np[b, t], cv2.COLOR_RGB2BGR)
            ok, enc = cv2.imencode(".jpg", bgr, encode_param)
            if ok:
                dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                if dec is not None:
                    arr_np[b, t] = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    degraded = torch.from_numpy(arr_np).permute(0, 1, 4, 2, 3).to(
        device=frames.device, dtype=frames.dtype
    ) / 255.0
    q_out = quality_vector.clone()
    scale = max(0.1, min(1.0, jpeg_quality / 100.0))
    q_out[:, 0] = q_out[:, 0] * scale
    q_out[:, 3] = q_out[:, 3] * scale
    return degraded, q_out


def apply_resolution_reduction(
    frames: torch.Tensor,
    quality_vector: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Downsample and upsample spatial resolution to simulate low-res video degradation."""
    bsz, n_t, c, h, w = frames.shape
    low_h = max(8, int(round(h * scale)))
    low_w = max(8, int(round(w * scale)))
    flat = frames.reshape(bsz * n_t, c, h, w)
    down = F.interpolate(flat, size=(low_h, low_w), mode="bilinear", align_corners=False)
    up = F.interpolate(down, size=(h, w), mode="bilinear", align_corners=False)
    q_out = quality_vector.clone()
    q_out[:, 0] = q_out[:, 0] * max(0.1, min(1.0, scale))
    q_out[:, 3] = q_out[:, 3] * max(0.1, min(1.0, scale ** 2))
    return up.reshape(bsz, n_t, c, h, w), q_out


def apply_audio_noise(
    log_mel: torch.Tensor,
    quality_vector: torch.Tensor,
    snr_db: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Add calibrated noise to Log-Mel spectrograms and update audio quality indicators."""
    noise_std = float(10.0 ** (-snr_db / 20.0)) * 12.0
    noise = torch.randn(
        log_mel.shape, generator=generator, dtype=log_mel.dtype, device=log_mel.device
    ) * noise_std
    degraded = log_mel + noise
    q_out = quality_vector.clone()
    snr_norm = max(0.0, min(1.0, (snr_db + 10.0) / 40.0))
    q_out[:, 4] = torch.minimum(q_out[:, 4], torch.full_like(q_out[:, 4], snr_norm))
    q_out[:, 7] = torch.full_like(q_out[:, 7], snr_norm)
    return degraded, q_out


def _evaluate_perturbed_loader(
    model: MultitaskMultimodalModel,
    dataloader: Any,
    device: torch.device,
    perturbation: str,
    level: float | int | None,
    sample_rate: int,
    hop_length: int,
    seed: int = 42,
) -> dict[str, Any]:
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []

    with torch.no_grad():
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

            if perturbation == "compression" and level is not None:
                scene_frames, quality_vector = apply_video_compression(
                    scene_frames, quality_vector, int(level)
                )
            elif perturbation == "resolution" and level is not None:
                scene_frames, quality_vector = apply_resolution_reduction(
                    scene_frames, quality_vector, float(level)
                )
            elif perturbation == "audio_noise" and level is not None:
                log_mel, quality_vector = apply_audio_noise(
                    log_mel, quality_vector, float(level), generator=gen
                )
            elif perturbation == "desync" and level is not None:
                shift_frames = max(1, int(round(float(level) * sample_rate / float(hop_length))))
                log_mel, audio_mask = shift_audio_temporally(log_mel, audio_mask, shift_frames)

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
            m_bool = sample_mask.bool()
            all_targets.append(batch["label"].to(device)[m_bool].cpu().numpy())
            all_probs.append(outputs["probs"][m_bool].cpu().numpy())
            all_weights.append(outputs["modality_weights"][m_bool].cpu().numpy())

    t_np = np.concatenate(all_targets, axis=0)
    p_np = np.concatenate(all_probs, axis=0)
    w_np = np.concatenate(all_weights, axis=0)
    class_names = [c.value for c in VCapAVCategory][: p_np.shape[1]]
    metrics = compute_multiclass_classification_metrics(
        t_np, p_np, class_names=class_names
    )
    metrics["mean_modality_weights"] = np.mean(w_np, axis=0).round(4).tolist()
    return metrics


def evaluate_robustness_suite(
    models_by_name: dict[str, MultitaskMultimodalModel],
    test_loader: Any,
    device: torch.device,
    experiment_config: ExperimentConfig | None = None,
    sample_rate: int = 16000,
    hop_length: int = 256,
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run clean + 4 perturbation sweeps on identical test data across models."""
    exp_cfg = experiment_config or ExperimentConfig()
    conditions: list[tuple[str, float | int | None]] = [("clean", None)]
    conditions.extend(("compression", q) for q in exp_cfg.jpeg_qualities)
    conditions.extend(("resolution", s) for s in exp_cfg.resolution_scales)
    conditions.extend(("audio_noise", snr) for snr in exp_cfg.audio_snr_dbs)
    conditions.extend(("desync", sec) for sec in exp_cfg.desync_shifts_sec)

    rows: list[dict[str, Any]] = []
    for model_name, model in models_by_name.items():
        for pert_name, level in conditions:
            metrics = _evaluate_perturbed_loader(
                model=model,
                dataloader=test_loader,
                device=device,
                perturbation=pert_name,
                level=level,
                sample_rate=sample_rate,
                hop_length=hop_length,
                seed=exp_cfg.seed,
            )
            rows.append(
                {
                    "model": model_name,
                    "perturbation": pert_name,
                    "level": level if level is not None else "none",
                    "accuracy": metrics["accuracy"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "roc_auc_ovr_macro": metrics["roc_auc_ovr_macro"],
                    "mean_gate_visual": metrics["mean_modality_weights"][0],
                    "mean_gate_audio": metrics["mean_modality_weights"][1],
                    "mean_gate_sync": metrics["mean_modality_weights"][2],
                }
            )

    payload = {"results": rows}
    if output_path is not None:
        out = Path(output_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
