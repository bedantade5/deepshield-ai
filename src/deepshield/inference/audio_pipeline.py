"""Audio extraction and Log-Mel tensor preparation for inference."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from deepshield.config import PreprocessingConfig
from deepshield.preprocessing.audio import ExtractedAudio, extract_audio_features


@dataclass
class AudioInferenceInputs:
    """Audio spectrogram tensors and diagnostics produced for inference."""

    extracted: ExtractedAudio
    log_mel_tensor: torch.Tensor  # float32 [1, 1, n_mels, max_mel_frames]
    audio_mask_tensor: torch.Tensor  # bool [1, max_mel_frames]
    audio_available: bool
    warnings: list[str] = field(default_factory=list)


def prepare_audio_for_inference(
    video_path: Path | str,
    preprocessing_config: PreprocessingConfig | None = None,
) -> AudioInferenceInputs:
    """Extract mono 16 kHz audio and compute standardized Log-Mel tensors."""
    cfg = preprocessing_config or PreprocessingConfig()
    extracted = extract_audio_features(video_path, config=cfg.audio)

    max_mel_frames = (
        int(
            math.ceil(
                cfg.audio.max_duration_sec
                * cfg.audio.sample_rate
                / float(cfg.audio.hop_length)
            )
        )
        + 1
    )
    mel_pad = np.zeros((cfg.audio.n_mels, max_mel_frames), dtype=np.float32)
    mask_pad = np.zeros((max_mel_frames,), dtype=bool)

    if extracted.audio_available and extracted.log_mel.size > 0:
        copy_t = min(int(extracted.log_mel.shape[1]), max_mel_frames)
        if copy_t > 0:
            mel_pad[:, :copy_t] = extracted.log_mel[:, :copy_t]
            mask_pad[:copy_t] = True

    mel_tensor = torch.from_numpy(mel_pad).unsqueeze(0).unsqueeze(0)
    mask_tensor = torch.from_numpy(mask_pad).unsqueeze(0)

    return AudioInferenceInputs(
        extracted=extracted,
        log_mel_tensor=mel_tensor,
        audio_mask_tensor=mask_tensor,
        audio_available=bool(extracted.audio_available and np.any(mask_pad)),
        warnings=list(extracted.warnings),
    )
