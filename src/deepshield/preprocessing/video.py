"""Video decoding, timestamp-preserving frame sampling, and scene resizing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from deepshield.config import VideoPreprocessingConfig
from deepshield.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class DecodedVideo:
    """Decoded scene frames with preserved per-frame timestamps and motion estimates."""

    frames: np.ndarray  # uint8 [T, H_s, W_s, 3] RGB standardized scene frames
    timestamps_sec: np.ndarray  # float64 [T]
    frame_indices: np.ndarray  # int64 [T]
    frame_motion: np.ndarray  # float32 [T] frame-to-frame normalized motion magnitude
    source_fps: float
    source_width: int
    source_height: int
    duration_sec: float
    unreadable_frames_count: int = 0
    valid: bool = True
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


def resize_scene_frame(
    frame_rgb: np.ndarray,
    target_size: tuple[int, int],
    mode: str = "letterbox",
) -> np.ndarray:
    """Resize a scene frame to `(target_w, target_h)` preserving context."""
    target_w, target_h = int(target_size[0]), int(target_size[1])
    src_h, src_w = frame_rgb.shape[:2]
    if src_h == target_h and src_w == target_w:
        return frame_rgb

    mode_l = mode.strip().lower()
    if mode_l == "resize":
        interp = cv2.INTER_AREA if (src_h > target_h or src_w > target_w) else cv2.INTER_LINEAR
        return cv2.resize(frame_rgb, (target_w, target_h), interpolation=interp).astype(np.uint8, copy=False)

    if mode_l == "center_crop":
        scale = max(target_w / max(src_w, 1), target_h / max(src_h, 1))
        new_w = max(target_w, int(round(src_w * scale)))
        new_h = max(target_h, int(round(src_h * scale)))
        resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        y0 = (new_h - target_h) // 2
        x0 = (new_w - target_w) // 2
        return resized[y0 : y0 + target_h, x0 : x0 + target_w].astype(np.uint8, copy=False)

    # Default: letterbox preserves entire environmental scene without cropping edges
    scale = min(target_w / max(src_w, 1), target_h / max(src_h, 1))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y_off = (target_h - new_h) // 2
    x_off = (target_w - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


def decode_video_frames(
    video_path: Path | str,
    config: VideoPreprocessingConfig | None = None,
    start_time_offset_sec: float = 0.0,
) -> DecodedVideo:
    """Decode scene frames at `config.target_fps` while preserving timestamps."""
    cfg = config or VideoPreprocessingConfig()
    path = Path(video_path).expanduser().resolve()
    if not path.is_file():
        return DecodedVideo(
            frames=np.empty((0, 0, 0, 3), dtype=np.uint8),
            timestamps_sec=np.empty((0,), dtype=np.float64),
            frame_indices=np.empty((0,), dtype=np.int64),
            frame_motion=np.empty((0,), dtype=np.float32),
            source_fps=0.0,
            source_width=0,
            source_height=0,
            duration_sec=0.0,
            valid=False,
            error=f"Video file not found: {path}",
        )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return DecodedVideo(
            frames=np.empty((0, 0, 0, 3), dtype=np.uint8),
            timestamps_sec=np.empty((0,), dtype=np.float64),
            frame_indices=np.empty((0,), dtype=np.int64),
            frame_motion=np.empty((0,), dtype=np.float32),
            source_fps=0.0,
            source_width=0,
            source_height=0,
            duration_sec=0.0,
            valid=False,
            error=f"Failed to open video container: {path}",
        )

    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    reported_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    warnings: list[str] = []
    if source_fps <= 0.0 or not np.isfinite(source_fps):
        warnings.append(f"Invalid source FPS ({source_fps}); assuming 25.0 fps fallback.")
        source_fps = 25.0

    target_interval = 1.0 / cfg.target_fps
    next_target_ts = start_time_offset_sec

    selected_frames: list[np.ndarray] = []
    selected_ts: list[float] = []
    selected_indices: list[int] = []
    motion_vals: list[float] = []

    raw_idx = 0
    unreadable = 0
    last_ts = start_time_offset_sec
    consecutive_failures = 0
    prev_gray: np.ndarray | None = None

    while len(selected_frames) < cfg.max_frames_per_video:
        grabbed = cap.grab()
        if not grabbed:
            if reported_frames > 0 and raw_idx < reported_frames - 1 and consecutive_failures < 3:
                unreadable += 1
                consecutive_failures += 1
                raw_idx += 1
                continue
            break

        consecutive_failures = 0
        pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        ts_sec = start_time_offset_sec + (
            (pos_msec / 1000.0) if (pos_msec > 0.0 or raw_idx == 0) else (raw_idx / source_fps)
        )
        if raw_idx > 0 and ts_sec <= last_ts:
            ts_sec = start_time_offset_sec + (raw_idx / source_fps)

        if ts_sec + 1e-6 >= next_target_ts:
            ret, bgr = cap.retrieve()
            if not ret or bgr is None or bgr.size == 0:
                unreadable += 1
            else:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if source_width <= 0 or source_height <= 0:
                    source_height, source_width = rgb.shape[:2]

                scene = resize_scene_frame(rgb, cfg.frame_size, mode=cfg.resize_mode)
                if cfg.compute_motion_features:
                    gray = cv2.cvtColor(scene, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
                    motion = float(np.mean(np.abs(gray - prev_gray))) if prev_gray is not None else 0.0
                    prev_gray = gray
                    motion_vals.append(motion)
                else:
                    motion_vals.append(0.0)

                selected_frames.append(scene)
                selected_ts.append(ts_sec)
                selected_indices.append(raw_idx)
                while next_target_ts <= ts_sec + 1e-6:
                    next_target_ts += target_interval

        last_ts = ts_sec
        raw_idx += 1

    cap.release()

    if not selected_frames:
        return DecodedVideo(
            frames=np.empty((0, 0, 0, 3), dtype=np.uint8),
            timestamps_sec=np.empty((0,), dtype=np.float64),
            frame_indices=np.empty((0,), dtype=np.int64),
            frame_motion=np.empty((0,), dtype=np.float32),
            source_fps=source_fps,
            source_width=source_width,
            source_height=source_height,
            duration_sec=0.0,
            unreadable_frames_count=unreadable,
            valid=False,
            warnings=warnings,
            error="No readable frames decoded from video.",
        )

    frames_arr = np.stack(selected_frames, axis=0).astype(np.uint8, copy=False)
    ts_arr = np.asarray(selected_ts, dtype=np.float64)
    idx_arr = np.asarray(selected_indices, dtype=np.int64)
    motion_arr = np.asarray(motion_vals, dtype=np.float32)
    duration_sec = max(last_ts - start_time_offset_sec + (1.0 / source_fps), float(ts_arr[-1] - ts_arr[0]))

    if unreadable > 0:
        warnings.append(f"Skipped {unreadable} unreadable frames during decoding.")

    return DecodedVideo(
        frames=frames_arr,
        timestamps_sec=ts_arr,
        frame_indices=idx_arr,
        frame_motion=motion_arr,
        source_fps=source_fps,
        source_width=source_width,
        source_height=source_height,
        duration_sec=duration_sec,
        unreadable_frames_count=unreadable,
        valid=True,
        warnings=warnings,
    )
