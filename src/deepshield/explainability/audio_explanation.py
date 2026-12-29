"""Log-Mel spectrogram analysis, band energy summary, and saliency rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


@dataclass
class AudioExplanationResult:
    """Audio spectrogram diagnostics and optional model gradient saliency."""

    band_energy_ratios: dict[str, float]
    temporal_saliency: np.ndarray  # float32 [T_mel] in [0, 1]
    spectrogram_figure_rgb: np.ndarray  # uint8 [H, W, 3]


def _fig_to_rgb_array(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    return buf[:, :, :3].copy()


def compute_audio_explanation(
    log_mel: np.ndarray,
    audio_model: nn.Module | None = None,
    log_mel_tensor: torch.Tensor | None = None,
    audio_mask_tensor: torch.Tensor | None = None,
    sample_rate: int = 16000,
    hop_length: int = 256,
) -> AudioExplanationResult:
    """Compute spectral band energy distribution, saliency, and a rendered spectrogram figure."""
    if log_mel.size == 0 or log_mel.shape[1] == 0:
        fig, ax = plt.subplots(figsize=(7.5, 3.0))
        ax.text(0.5, 0.5, "No audio stream available", ha="center", va="center", fontsize=12)
        ax.axis("off")
        fig.tight_layout()
        img = _fig_to_rgb_array(fig)
        plt.close(fig)
        return AudioExplanationResult(
            band_energy_ratios={"low_band": 0.0, "mid_band": 0.0, "high_band": 0.0},
            temporal_saliency=np.zeros((0,), dtype=np.float32),
            spectrogram_figure_rgb=img,
        )

    n_mels, n_frames = log_mel.shape
    # Convert dB back to relative linear energy for band-ratio summaries
    rel_lin = np.power(10.0, np.clip(log_mel - float(np.max(log_mel)), -80.0, 0.0) / 10.0)
    b1 = max(1, n_mels // 3)
    b2 = max(b1 + 1, (2 * n_mels) // 3)
    e_low = float(np.sum(rel_lin[:b1]))
    e_mid = float(np.sum(rel_lin[b1:b2]))
    e_high = float(np.sum(rel_lin[b2:]))
    total_e = max(e_low + e_mid + e_high, 1e-12)

    band_ratios = {
        "low_band": round(e_low / total_e, 4),
        "mid_band": round(e_mid / total_e, 4),
        "high_band": round(e_high / total_e, 4),
    }

    # Gradient-based temporal saliency when AudioLogMelCNN is provided
    saliency = np.zeros((n_frames,), dtype=np.float32)
    if audio_model is not None and log_mel_tensor is not None:
        was_training = audio_model.training
        audio_model.eval()
        try:
            inp = log_mel_tensor.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                audio_model.zero_grad(set_to_none=True)
                out = audio_model(inp, audio_mask=audio_mask_tensor)
                out["logits"].sum().backward()
            if inp.grad is not None:
                grad_t = inp.grad[0, 0, :, :n_frames].abs().mean(dim=0).detach().cpu().numpy()
                max_g = float(np.max(grad_t))
                if max_g > 1e-8:
                    saliency = (grad_t / max_g).astype(np.float32)
        except Exception:
            pass
        finally:
            audio_model.zero_grad(set_to_none=True)
            audio_model.train(was_training)

    duration_sec = n_frames * (hop_length / float(sample_rate))
    fig, ax = plt.subplots(figsize=(8.0, 3.2))
    im = ax.imshow(
        log_mel,
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=[0.0, duration_sec, 0, n_mels],
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mel Bin")
    ax.set_title("Log-Mel Spectrogram (dB)")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    spec_rgb = _fig_to_rgb_array(fig)
    plt.close(fig)

    return AudioExplanationResult(
        band_energy_ratios=band_ratios,
        temporal_saliency=saliency,
        spectrogram_figure_rgb=spec_rgb,
    )
