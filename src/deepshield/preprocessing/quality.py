"""Modality-quality metrics for visual scene and environmental audio streams."""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel, Field

from deepshield.preprocessing.audio import ExtractedAudio
from deepshield.preprocessing.video import DecodedVideo


class ModalityQualityReport(BaseModel):
    """Per-sample visual scene and environmental audio quality indicators."""

    # Visual scene quality
    source_width: int = 0
    source_height: int = 0
    resolution_megapixels: float = 0.0
    decoded_frames_count: int = 0
    unreadable_frames_count: int = 0
    valid_frame_ratio: float = 0.0
    mean_blur_laplacian: float = 0.0
    mean_brightness: float = 0.0
    mean_temporal_motion: float = 0.0
    visual_quality_score: float = Field(default=0.0, ge=0.0, le=1.0)

    # Environmental audio quality
    audio_available: bool = False
    audio_reason: str | None = None
    audio_duration_sec: float = 0.0
    sample_rate: int = 0
    rms_db: float = -80.0
    peak_amplitude: float = 0.0
    silence_ratio: float = 1.0
    clipping_ratio: float = 0.0
    spectral_snr_proxy_db: float = 0.0
    spectral_flatness: float = 0.0
    audio_quality_score: float = Field(default=0.0, ge=0.0, le=1.0)

    def to_feature_vector(self) -> np.ndarray:
        """Return compact float32 `[8]` quality summary vector for RAGMF gating."""
        return np.asarray(
            [
                self.visual_quality_score,
                self.valid_frame_ratio,
                min(1.0, self.mean_blur_laplacian / 300.0),
                min(1.0, self.mean_temporal_motion * 5.0),
                self.audio_quality_score,
                1.0 if self.audio_available else 0.0,
                1.0 - self.silence_ratio,
                max(0.0, min(1.0, (self.spectral_snr_proxy_db + 10.0) / 40.0)),
            ],
            dtype=np.float32,
        )


def _laplacian_sharpness(rgb_img: np.ndarray) -> float:
    if rgb_img.size == 0:
        return 0.0
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _compute_spectral_metrics(waveform: np.ndarray, sr: int) -> tuple[float, float]:
    """Return `(spectral_snr_proxy_db, spectral_flatness)` for general environmental audio."""
    if waveform.size < 256 or sr <= 0:
        return 0.0, 0.0
    power = np.abs(np.fft.rfft(waveform.astype(np.float64))) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(waveform.size, d=1.0 / float(sr))

    # Environmental audio spans broad frequencies (100 Hz - 6000 Hz)
    active_mask = (freqs >= 100.0) & (freqs <= min(6000.0, 0.45 * sr))
    floor_mask = (freqs > min(6000.0, 0.45 * sr)) | (freqs < 60.0)
    sig_energy = float(np.mean(power[active_mask])) if np.any(active_mask) else 1e-12
    noise_floor = float(np.median(power[floor_mask])) if np.any(floor_mask) else 1e-12
    snr_db = float(10.0 * np.log10(max(sig_energy, 1e-12) / max(noise_floor, 1e-12)))

    geom_mean = float(np.exp(np.mean(np.log(power))))
    arith_mean = float(np.mean(power))
    flatness = float(geom_mean / max(arith_mean, 1e-12))
    return snr_db, flatness


def assess_modality_quality(
    decoded_video: DecodedVideo,
    extracted_audio: ExtractedAudio,
) -> ModalityQualityReport:
    """Compute visual scene and environmental audio quality indicators."""
    n_decoded = int(decoded_video.frames.shape[0]) if decoded_video.valid else 0
    total_attempts = n_decoded + int(decoded_video.unreadable_frames_count)
    valid_frame_ratio = (n_decoded / float(total_attempts)) if total_attempts > 0 else 0.0

    sharpness_vals: list[float] = []
    brightness_vals: list[float] = []
    for idx in range(n_decoded):
        frame = decoded_video.frames[idx]
        sharpness_vals.append(_laplacian_sharpness(frame))
        brightness_vals.append(float(np.mean(frame) / 255.0))

    mean_sharpness = float(np.mean(sharpness_vals)) if sharpness_vals else 0.0
    mean_brightness = float(np.mean(brightness_vals)) if brightness_vals else 0.0
    mean_motion = (
        float(np.mean(decoded_video.frame_motion))
        if decoded_video.frame_motion.size > 0
        else 0.0
    )

    res_score = min(1.0, (decoded_video.source_width * decoded_video.source_height) / (640.0 * 360.0))
    sharp_score = min(1.0, mean_sharpness / 150.0)
    exposure_score = max(0.0, 1.0 - abs(mean_brightness - 0.5) * 2.0)
    visual_quality = (
        0.35 * valid_frame_ratio
        + 0.30 * sharp_score
        + 0.25 * res_score
        + 0.10 * exposure_score
    ) if decoded_video.valid else 0.0

    if extracted_audio.audio_available and extracted_audio.waveform.size > 0:
        wf = extracted_audio.waveform
        rms_db = float(20.0 * np.log10(max(extracted_audio.raw_rms, 1e-6)))
        frame_len = max(1, int(0.02 * extracted_audio.sample_rate))
        n_chunks = wf.size // frame_len
        if n_chunks > 0:
            framed = wf[: n_chunks * frame_len].reshape(n_chunks, frame_len)
            chunk_rms = np.sqrt(np.mean(np.square(framed, dtype=np.float64), axis=1))
            silence_ratio = float(np.mean(chunk_rms < 0.015))
        else:
            silence_ratio = 1.0 if extracted_audio.raw_rms < 0.015 else 0.0

        snr_db, flatness = _compute_spectral_metrics(wf, extracted_audio.sample_rate)
        activity_score = 1.0 - silence_ratio
        energy_score = max(0.0, min(1.0, (rms_db + 55.0) / 40.0))
        snr_score = max(0.0, min(1.0, (snr_db + 5.0) / 30.0))
        clip_penalty = max(0.0, 1.0 - 5.0 * extracted_audio.raw_clipping_ratio)
        audio_quality = (
            0.35 * energy_score + 0.35 * snr_score + 0.20 * activity_score + 0.10 * clip_penalty
        )
    else:
        rms_db = -80.0
        silence_ratio = 1.0
        snr_db = 0.0
        flatness = 0.0
        audio_quality = 0.0

    return ModalityQualityReport(
        source_width=decoded_video.source_width,
        source_height=decoded_video.source_height,
        resolution_megapixels=round((decoded_video.source_width * decoded_video.source_height) / 1_000_000.0, 4),
        decoded_frames_count=n_decoded,
        unreadable_frames_count=decoded_video.unreadable_frames_count,
        valid_frame_ratio=round(valid_frame_ratio, 4),
        mean_blur_laplacian=round(mean_sharpness, 2),
        mean_brightness=round(mean_brightness, 4),
        mean_temporal_motion=round(mean_motion, 5),
        visual_quality_score=round(float(max(0.0, min(1.0, visual_quality))), 4),
        audio_available=extracted_audio.audio_available,
        audio_reason=extracted_audio.error,
        audio_duration_sec=round(extracted_audio.duration_sec, 4),
        sample_rate=extracted_audio.sample_rate,
        rms_db=round(rms_db, 2),
        peak_amplitude=round(extracted_audio.raw_peak, 4),
        silence_ratio=round(silence_ratio, 4),
        clipping_ratio=round(extracted_audio.raw_clipping_ratio, 5),
        spectral_snr_proxy_db=round(snr_db, 2),
        spectral_flatness=round(flatness, 5),
        audio_quality_score=round(float(max(0.0, min(1.0, audio_quality))), 4),
    )
