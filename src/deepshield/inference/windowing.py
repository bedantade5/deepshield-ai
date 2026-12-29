"""Exploratory window-level suspiciousness scoring over aligned time intervals."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from pydantic import BaseModel

from deepshield.config import PreprocessingConfig
from deepshield.preprocessing.synchronization import (
    AlignedAudioVisualSegments,
    align_audio_video_windows,
)

EXPLORATORY_WINDOW_DISCLAIMER = (
    "Window-level suspiciousness scores are exploratory interval estimates derived from "
    "sliding visual scene and audio-visual correspondence windows. VCapAV does not provide "
    "validated ground-truth temporal manipulation timestamps, so these intervals must not be "
    "interpreted as verified segment localization."
)


class ExploratoryWindowScore(BaseModel):
    """Exploratory suspiciousness scores for one `[start_sec, end_sec]` interval."""

    window_index: int
    start_sec: float
    end_sec: float
    visual_suspiciousness: float | None = None
    sync_mismatch_score: float | None = None
    combined_suspiciousness: float
    video_coverage: float
    audio_coverage: float
    valid: bool
    representative_frame_idx: int | None = None
    exploratory: bool = True


def compute_exploratory_window_scores(
    video_timestamps_sec: np.ndarray,
    mel_timestamps_sec: np.ndarray,
    scene_frames_tensor: torch.Tensor,
    log_mel_tensor: torch.Tensor,
    visual_mask_tensor: torch.Tensor,
    audio_mask_tensor: torch.Tensor,
    audio_available: bool,
    preprocessing_config: PreprocessingConfig,
    visual_branch: nn.Module | None = None,
    sync_branch: nn.Module | None = None,
    device: torch.device = torch.device("cpu"),
) -> tuple[list[ExploratoryWindowScore], AlignedAudioVisualSegments]:
    """Compute exploratory per-window visual scene and audio-visual sync suspiciousness scores."""
    sync_seg = align_audio_video_windows(
        video_timestamps_sec=video_timestamps_sec,
        mel_timestamps_sec=mel_timestamps_sec,
        sync_config=preprocessing_config.synchronization,
        video_config=preprocessing_config.video,
        audio_config=preprocessing_config.audio,
        audio_available=audio_available,
    )

    scores: list[ExploratoryWindowScore] = []
    t_v = scene_frames_tensor.shape[1]
    t_mel = log_mel_tensor.shape[-1]

    with torch.no_grad():
        for w in sync_seg.windows:
            v_indices = [idx for idx in w.video_indices if 0 <= idx < t_v]
            vis_score: float | None = None
            sync_mismatch: float | None = None

            if visual_branch is not None and v_indices:
                v_idx_t = torch.tensor(v_indices, dtype=torch.long, device=device)
                w_scenes = scene_frames_tensor[:, v_idx_t].to(device)
                w_vmask = visual_mask_tensor[:, v_idx_t].to(device)
                v_out = visual_branch(w_scenes, visual_mask=w_vmask)
                vis_score = float(v_out["probs"].reshape(-1)[0].item())

            if (
                sync_branch is not None
                and audio_available
                and v_indices
                and w.mel_end_idx > w.mel_start_idx
                and w.mel_start_idx < t_mel
            ):
                v_idx_t = torch.tensor(v_indices, dtype=torch.long, device=device)
                w_scenes = scene_frames_tensor[:, v_idx_t].to(device)
                w_vmask = visual_mask_tensor[:, v_idx_t].to(device)
                m_end = min(w.mel_end_idx, t_mel)
                w_mel = log_mel_tensor[:, :, :, w.mel_start_idx : m_end].to(device)
                w_amask = audio_mask_tensor[:, w.mel_start_idx : m_end].to(device)
                s_out = sync_branch.forward_pair(w_scenes, w_mel, w_vmask, w_amask)
                sync_prob = float(s_out["probs"].reshape(-1)[0].item())
                sync_mismatch = float(1.0 - sync_prob)

            if vis_score is not None and sync_mismatch is not None:
                combined = 0.70 * vis_score + 0.30 * sync_mismatch
            elif vis_score is not None:
                combined = vis_score
            elif sync_mismatch is not None:
                combined = sync_mismatch
            else:
                combined = 0.0

            rep_idx = v_indices[len(v_indices) // 2] if v_indices else None
            scores.append(
                ExploratoryWindowScore(
                    window_index=w.window_index,
                    start_sec=round(w.start_sec, 3),
                    end_sec=round(w.end_sec, 3),
                    visual_suspiciousness=round(vis_score, 4) if vis_score is not None else None,
                    sync_mismatch_score=round(sync_mismatch, 4) if sync_mismatch is not None else None,
                    combined_suspiciousness=round(float(combined), 4),
                    video_coverage=round(w.video_coverage, 3),
                    audio_coverage=round(w.audio_coverage, 3),
                    valid=w.valid,
                    representative_frame_idx=rep_idx,
                    exploratory=True,
                )
            )

    return scores, sync_seg
