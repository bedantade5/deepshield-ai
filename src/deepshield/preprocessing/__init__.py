"""Media probing, scene/audio extraction, alignment, quality, and caching."""

from deepshield.preprocessing.audio import (
    ExtractedAudio,
    build_mel_filterbank,
    compute_log_mel_spectrogram,
    extract_audio_features,
)
from deepshield.preprocessing.cache import (
    ProcessedSample,
    compute_preprocessing_fingerprint,
    load_processed_sample,
    preprocess_sample,
    resolve_cache_root,
    run_preprocessing_pipeline,
    sample_cache_path,
    save_processed_sample,
)
from deepshield.preprocessing.media_probe import MediaProbeResult, probe_media
from deepshield.preprocessing.quality import ModalityQualityReport, assess_modality_quality
from deepshield.preprocessing.synchronization import (
    AlignedAudioVisualSegments,
    AlignedWindow,
    align_audio_video_windows,
)
from deepshield.preprocessing.video import (
    DecodedVideo,
    decode_video_frames,
    resize_scene_frame,
)

__all__ = [
    "AlignedAudioVisualSegments",
    "AlignedWindow",
    "DecodedVideo",
    "ExtractedAudio",
    "MediaProbeResult",
    "ModalityQualityReport",
    "ProcessedSample",
    "align_audio_video_windows",
    "assess_modality_quality",
    "build_mel_filterbank",
    "compute_log_mel_spectrogram",
    "compute_preprocessing_fingerprint",
    "decode_video_frames",
    "extract_audio_features",
    "load_processed_sample",
    "preprocess_sample",
    "probe_media",
    "resize_scene_frame",
    "resolve_cache_root",
    "run_preprocessing_pipeline",
    "sample_cache_path",
    "save_processed_sample",
]
