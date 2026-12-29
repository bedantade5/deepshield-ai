"""Timestamp-based alignment of audio and video segments into sync windows."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from deepshield.config import (
    AudioPreprocessingConfig,
    SynchronizationConfig,
    VideoPreprocessingConfig,
)


@dataclass(frozen=True)
class AlignedWindow:
    """Metadata for one timestamp-aligned audio-visual window."""

    window_index: int
    start_sec: float
    end_sec: float
    video_indices: tuple[int, ...]
    mel_start_idx: int
    mel_end_idx: int
    video_coverage: float
    audio_coverage: float
    valid: bool


@dataclass
class AlignedAudioVisualSegments:
    """Tensor-ready alignment indices connecting video frames and Log-Mel segments."""

    windows: list[AlignedWindow]
    window_timestamps_sec: np.ndarray  # float64 [W, 2] -> (start_sec, end_sec)
    window_frame_indices: np.ndarray  # int64 [W, L_v_win] (-1 padded)
    window_mel_bounds: np.ndarray  # int64 [W, 2] -> (start_idx, end_idx)
    window_valid_mask: np.ndarray  # bool [W]


def align_audio_video_windows(
    video_timestamps_sec: np.ndarray,
    mel_timestamps_sec: np.ndarray,
    sync_config: SynchronizationConfig | None = None,
    video_config: VideoPreprocessingConfig | None = None,
    audio_config: AudioPreprocessingConfig | None = None,
    audio_available: bool = True,
) -> AlignedAudioVisualSegments:
    """Slice extracted video frames and Log-Mel frames into aligned `[start, end]` windows."""
    s_cfg = sync_config or SynchronizationConfig()
    v_cfg = video_config or VideoPreprocessingConfig()
    a_cfg = audio_config or AudioPreprocessingConfig()

    expected_v_frames = max(1, int(round(s_cfg.window_sec * v_cfg.target_fps)))
    expected_mel_frames = max(
        1, int(round(s_cfg.window_sec * (a_cfg.sample_rate / float(a_cfg.hop_length))))
    )

    if video_timestamps_sec.size == 0:
        return AlignedAudioVisualSegments(
            windows=[],
            window_timestamps_sec=np.zeros((0, 2), dtype=np.float64),
            window_frame_indices=np.full((0, expected_v_frames), -1, dtype=np.int64),
            window_mel_bounds=np.zeros((0, 2), dtype=np.int64),
            window_valid_mask=np.zeros((0,), dtype=bool),
        )

    v_start = float(video_timestamps_sec[0])
    v_end = float(video_timestamps_sec[-1]) + (1.0 / v_cfg.target_fps)

    if audio_available and mel_timestamps_sec.size > 0:
        a_start = float(mel_timestamps_sec[0])
        a_end = float(mel_timestamps_sec[-1]) + (a_cfg.hop_length / float(a_cfg.sample_rate))
        timeline_start = max(v_start, a_start)
        timeline_end = min(v_end, a_end)
        if timeline_end <= timeline_start:
            timeline_start, timeline_end = v_start, v_end
    else:
        timeline_start, timeline_end = v_start, v_end

    # Ensure at least one window is generated when clip is shorter than window_sec.
    effective_end = max(timeline_end, timeline_start + s_cfg.window_sec)
    n_possible = 1 + max(
        0, int(math.floor((effective_end - timeline_start - s_cfg.window_sec + 1e-6) / s_cfg.stride_sec))
    )
    n_windows = min(s_cfg.max_windows, n_possible)

    windows: list[AlignedWindow] = []
    max_win_v = expected_v_frames
    raw_frame_lists: list[list[int]] = []

    for w_idx in range(n_windows):
        w_start = timeline_start + w_idx * s_cfg.stride_sec
        w_end = w_start + s_cfg.window_sec

        v_mask = (video_timestamps_sec >= w_start - 1e-6) & (video_timestamps_sec < w_end - 1e-6)
        v_indices = np.nonzero(v_mask)[0].tolist()
        max_win_v = max(max_win_v, len(v_indices))

        if audio_available and mel_timestamps_sec.size > 0:
            a_mask = (mel_timestamps_sec >= w_start - 1e-6) & (mel_timestamps_sec < w_end - 1e-6)
            a_indices = np.nonzero(a_mask)[0]
            if a_indices.size > 0:
                mel_start = int(a_indices[0])
                mel_end = int(a_indices[-1]) + 1
                n_mel = mel_end - mel_start
            else:
                mel_start, mel_end, n_mel = 0, 0, 0
            a_cov = min(1.0, n_mel / float(expected_mel_frames))
        else:
            mel_start, mel_end, a_cov = 0, 0, 0.0

        v_cov = min(1.0, len(v_indices) / float(expected_v_frames))
        is_valid = (v_cov >= s_cfg.min_window_coverage) and (
            (not audio_available) or (a_cov >= s_cfg.min_window_coverage)
        )

        raw_frame_lists.append(v_indices)
        windows.append(
            AlignedWindow(
                window_index=w_idx,
                start_sec=float(w_start),
                end_sec=float(w_end),
                video_indices=tuple(v_indices),
                mel_start_idx=mel_start,
                mel_end_idx=mel_end,
                video_coverage=float(v_cov),
                audio_coverage=float(a_cov),
                valid=bool(is_valid),
            )
        )

    ts_arr = np.asarray([[w.start_sec, w.end_sec] for w in windows], dtype=np.float64)
    frame_idx_arr = np.full((len(windows), max_win_v), -1, dtype=np.int64)
    for w_idx, indices in enumerate(raw_frame_lists):
        if indices:
            frame_idx_arr[w_idx, : len(indices)] = np.asarray(indices, dtype=np.int64)

    mel_bounds_arr = np.asarray(
        [[w.mel_start_idx, w.mel_end_idx] for w in windows], dtype=np.int64
    )
    valid_arr = np.asarray([w.valid for w in windows], dtype=bool)

    return AlignedAudioVisualSegments(
        windows=windows,
        window_timestamps_sec=ts_arr,
        window_frame_indices=frame_idx_arr,
        window_mel_bounds=mel_bounds_arr,
        window_valid_mask=valid_arr,
    )
