"""Video validation and visual scene preprocessing for inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from deepshield.config import DataConfig, PreprocessingConfig
from deepshield.preprocessing.media_probe import MediaProbeResult, probe_media
from deepshield.preprocessing.video import DecodedVideo, decode_video_frames


class VideoValidationError(ValueError):
    """Raised when an uploaded video fails format, readability, or duration checks."""


@dataclass
class VideoInferenceInputs:
    """Visual scene tensors and intermediate artifacts produced for inference."""

    probe: MediaProbeResult
    decoded: DecodedVideo
    scene_crops: np.ndarray  # uint8 [T, H, W, 3]
    frame_valid_mask: np.ndarray  # bool [T]
    scene_frames_tensor: torch.Tensor  # float32 [1, T_pad, 3, H, W]
    visual_mask_tensor: torch.Tensor  # bool [1, T_pad]
    visual_available: bool
    warnings: list[str] = field(default_factory=list)


def validate_video_file(
    video_path: Path | str,
    data_config: DataConfig | None = None,
    ffmpeg_path: str | None = None,
    min_duration_sec: float = 0.1,
    max_duration_sec: float = 600.0,
) -> MediaProbeResult:
    """Validate file existence, extension, readability, video stream presence, and duration."""
    cfg = data_config or DataConfig()
    path = Path(video_path).expanduser().resolve()

    if not path.is_file():
        raise VideoValidationError(f"Video file does not exist: {path}")
    if path.stat().st_size == 0:
        raise VideoValidationError(f"Video file is empty (0 bytes): {path.name}")

    ext = path.suffix.lower()
    if ext not in cfg.video_extensions:
        raise VideoValidationError(
            f"Unsupported video format {ext!r}. Supported extensions: {cfg.video_extensions}"
        )

    probe = probe_media(path, ffmpeg_path=ffmpeg_path)
    if probe.error and not probe.has_video:
        raise VideoValidationError(f"Corrupt or unreadable video container: {probe.error}")
    if not probe.has_video:
        raise VideoValidationError(f"No readable video stream found in {path.name}.")
    if probe.video_duration_sec > 0.0:
        if probe.video_duration_sec < min_duration_sec:
            raise VideoValidationError(
                f"Video duration ({probe.video_duration_sec:.2f}s) is shorter than minimum {min_duration_sec}s."
            )
        if probe.video_duration_sec > max_duration_sec:
            raise VideoValidationError(
                f"Video duration ({probe.video_duration_sec:.2f}s) exceeds maximum {max_duration_sec}s."
            )
    return probe


def prepare_video_for_inference(
    video_path: Path | str,
    probe: MediaProbeResult,
    preprocessing_config: PreprocessingConfig | None = None,
) -> VideoInferenceInputs:
    """Decode frames, resize scene crops, and prepare visual tensors."""
    cfg = preprocessing_config or PreprocessingConfig()
    decoded = decode_video_frames(
        video_path,
        config=cfg.video,
        start_time_offset_sec=probe.video_start_time_sec,
    )
    if not decoded.valid or decoded.frames.shape[0] == 0:
        raise VideoValidationError(
            decoded.error or "No readable frames could be decoded from the uploaded video."
        )

    scene_crops = decoded.frames.astype(np.uint8, copy=False)
    frame_valid_mask = np.ones((scene_crops.shape[0],), dtype=bool)
    warnings = list(decoded.warnings)

    max_t = cfg.video.max_frames_per_video
    frame_w, frame_h = cfg.video.frame_size
    n_t = min(scene_crops.shape[0], max_t)

    scenes_pad = np.zeros((max_t, frame_h, frame_w, 3), dtype=np.uint8)
    vis_mask = np.zeros((max_t,), dtype=bool)

    scenes_pad[:n_t] = scene_crops[:n_t]
    vis_mask[:n_t] = True

    scene_tensor = (
        torch.from_numpy(scenes_pad).permute(0, 3, 1, 2).float().unsqueeze(0) / 255.0
    )
    vis_mask_tensor = torch.from_numpy(vis_mask).unsqueeze(0)

    return VideoInferenceInputs(
        probe=probe,
        decoded=decoded,
        scene_crops=scene_crops,
        frame_valid_mask=frame_valid_mask,
        scene_frames_tensor=scene_tensor,
        visual_mask_tensor=vis_mask_tensor,
        visual_available=n_t > 0,
        warnings=warnings,
    )
