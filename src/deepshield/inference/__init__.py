"""Unified inference pipeline, exploratory windowing, and report generation."""

from deepshield.inference.aggregation import (
    EVIDENCE_DISCLAIMER,
    VideoAnalysisResult,
    VideoMetadataSummary,
    VisualArtifactBundle,
    aggregate_prediction_probabilities,
)
from deepshield.inference.analyzer import DeepShieldAnalyzer, discover_checkpoints
from deepshield.inference.audio_pipeline import (
    AudioInferenceInputs,
    prepare_audio_for_inference,
)
from deepshield.inference.report import (
    build_analysis_report_html,
    build_analysis_report_json,
    build_analysis_report_markdown,
    save_analysis_reports,
)
from deepshield.inference.video_pipeline import (
    VideoInferenceInputs,
    VideoValidationError,
    prepare_video_for_inference,
    validate_video_file,
)
from deepshield.inference.windowing import (
    EXPLORATORY_WINDOW_DISCLAIMER,
    ExploratoryWindowScore,
    compute_exploratory_window_scores,
)

__all__ = [
    "AudioInferenceInputs",
    "DeepShieldAnalyzer",
    "EVIDENCE_DISCLAIMER",
    "EXPLORATORY_WINDOW_DISCLAIMER",
    "ExploratoryWindowScore",
    "VideoAnalysisResult",
    "VideoInferenceInputs",
    "VideoMetadataSummary",
    "VideoValidationError",
    "VisualArtifactBundle",
    "aggregate_prediction_probabilities",
    "build_analysis_report_html",
    "build_analysis_report_json",
    "build_analysis_report_markdown",
    "compute_exploratory_window_scores",
    "discover_checkpoints",
    "prepare_audio_for_inference",
    "prepare_video_for_inference",
    "save_analysis_reports",
    "validate_video_file",
]
