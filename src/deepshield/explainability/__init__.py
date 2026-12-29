"""Explainability tools: Grad-CAM, spectrogram analysis, and fusion interpretation."""

from deepshield.explainability.audio_explanation import (
    AudioExplanationResult,
    compute_audio_explanation,
)
from deepshield.explainability.fusion_analysis import explain_fusion_decision
from deepshield.explainability.gradcam import GradCAMResult, compute_visual_gradcam

__all__ = [
    "AudioExplanationResult",
    "GradCAMResult",
    "compute_audio_explanation",
    "compute_visual_gradcam",
    "explain_fusion_decision",
]
