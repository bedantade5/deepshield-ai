"""Structured inference result schemas and score aggregation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from deepshield.data.labels import ID_TO_CLASS
from deepshield.inference.windowing import (
    EXPLORATORY_WINDOW_DISCLAIMER,
    ExploratoryWindowScore,
)
from deepshield.preprocessing.quality import ModalityQualityReport

EVIDENCE_DISCLAIMER = (
    "Predictions produced by DeepShield AI represent statistical model-generated evidence "
    "based on VCapAV environmental audio-visual training patterns, not definitive proof of "
    "authenticity or synthetic manipulation. Results should be interpreted alongside quality "
    "diagnostics and independent verification."
)


class VideoMetadataSummary(BaseModel):
    """Metadata summary of the analyzed video."""

    filename: str
    file_size_bytes: int
    width: int
    height: int
    fps: float
    duration_sec: float
    decoded_frames: int
    has_video: bool
    has_audio: bool
    video_codec: str | None = None
    audio_codec: str | None = None
    probe_backend: str = "opencv"


class VideoAnalysisResult(BaseModel):
    """JSON-serializable structured prediction and diagnostic output."""

    video_metadata: VideoMetadataSummary
    predicted_class: str
    predicted_class_id: int
    predicted_description: str
    overall_manipulation_prob: float = Field(ge=0.0, le=1.0)
    class_probabilities: dict[str, float]
    visual_synthetic_prob: float = Field(ge=0.0, le=1.0)
    audio_synthetic_prob: float = Field(ge=0.0, le=1.0)
    sync_consistency_prob: float = Field(ge=0.0, le=1.0)
    modality_weights: dict[str, float]
    quality: ModalityQualityReport
    fusion_explanation: dict[str, Any]
    audio_band_energy: dict[str, float]
    exploratory_windows: list[ExploratoryWindowScore] = Field(default_factory=list)
    window_disclaimer: str = EXPLORATORY_WINDOW_DISCLAIMER
    evidence_disclaimer: str = EVIDENCE_DISCLAIMER
    checkpoint_info: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


@dataclass
class VisualArtifactBundle:
    """In-memory visual/audio arrays used by the dashboard and HTML report."""

    scene_crops: np.ndarray  # uint8 [T, H, W, 3]
    video_timestamps_sec: np.ndarray  # float64 [T]
    gradcam_frame_indices: list[int]
    gradcam_overlays_rgb: np.ndarray | None  # uint8 [K, H, W, 3]
    gradcam_layer_name: str | None
    spectrogram_rgb: np.ndarray | None  # uint8 [H, W, 3]
    temporal_saliency: np.ndarray | None


def aggregate_prediction_probabilities(
    class_probs_vec: np.ndarray,
) -> tuple[str, int, str, float, dict[str, float]]:
    """Convert softmax probability vector into canonical VCapAV class name, ID, and summary probs."""
    probs = np.asarray(class_probs_vec, dtype=np.float64).reshape(-1)
    n_classes = int(probs.shape[0])
    if n_classes not in range(2, len(ID_TO_CLASS) + 1):
        raise ValueError(
            f"Expected between 2 and {len(ID_TO_CLASS)} class probabilities, got shape {probs.shape}."
        )
    probs = np.clip(probs, 0.0, 1.0)
    probs = probs / max(float(probs.sum()), 1e-12)

    pred_id = int(np.argmax(probs))
    pred_cls = ID_TO_CLASS[pred_id]
    class_probs = {
        ID_TO_CLASS[i].value: round(float(probs[i]), 6) for i in range(n_classes)
    }
    overall_manip_prob = round(float(1.0 - probs[0]), 6)
    return pred_cls.value, pred_id, pred_cls.description, overall_manip_prob, class_probs
