"""Environmental audio extraction, mono/16kHz resampling, and Log-Mel spectrograms."""

from __future__ import annotations

import io
import math
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

from deepshield.config import AudioPreprocessingConfig
from deepshield.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ExtractedAudio:
    """Standardized environmental audio waveform and Log-Mel spectrogram with timestamps."""

    waveform: np.ndarray  # float32 [N]
    sample_rate: int
    original_sample_rate: int
    original_channels: int
    start_time_sec: float
    duration_sec: float
    log_mel: np.ndarray  # float32 [n_mels, T_mel]
    mel_timestamps_sec: np.ndarray  # float64 [T_mel]
    raw_rms: float = 0.0
    raw_peak: float = 0.0
    raw_clipping_ratio: float = 0.0
    audio_available: bool = True
    backend_used: str = "none"
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


def _resolve_ffmpeg(ffmpeg_path: str | None = None) -> str | None:
    if ffmpeg_path:
        candidate = Path(ffmpeg_path).expanduser()
        if candidate.is_file():
            return str(candidate)
    return shutil.which("ffmpeg")


def _resolve_ffprobe(ffmpeg_path: str | None = None) -> str | None:
    if ffmpeg_path:
        ff_path = Path(ffmpeg_path).expanduser()
        candidate = ff_path.parent / ("ffprobe.exe" if ff_path.suffix.lower() == ".exe" else "ffprobe")
        if candidate.is_file():
            return str(candidate)
    return shutil.which("ffprobe")


def _probe_audio_start_time(media_path: Path, ffmpeg_path: str | None) -> tuple[bool | None, float]:
    ffprobe_bin = _resolve_ffprobe(ffmpeg_path)
    if ffprobe_bin is None:
        return None, 0.0

    import json

    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_type,start_time",
        "-of",
        "json",
        str(media_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        if proc.returncode != 0:
            return None, 0.0
        payload = json.loads(proc.stdout or "{}")
        streams = payload.get("streams", [])
        if not streams:
            return False, 0.0
        start_val = streams[0].get("start_time", 0.0)
        return True, float(start_val or 0.0)
    except Exception:
        return None, 0.0


def _pcm_to_float32(data: np.ndarray) -> np.ndarray:
    if np.issubdtype(data.dtype, np.floating):
        return data.astype(np.float32, copy=False)
    if data.dtype == np.uint8:
        return ((data.astype(np.float32) - 128.0) / 128.0).astype(np.float32)
    info = np.iinfo(data.dtype)
    scale = float(max(abs(info.min), abs(info.max)))
    return (data.astype(np.float32) / scale).astype(np.float32)


def _read_wav_bytes_or_path(source: Path | bytes) -> tuple[np.ndarray, int, int]:
    if isinstance(source, bytes):
        sr, data = wavfile.read(io.BytesIO(source))
    else:
        sr, data = wavfile.read(str(source))
    arr = _pcm_to_float32(data)
    channels = 1 if arr.ndim == 1 else arr.shape[1]
    return arr, int(sr), int(channels)


def _load_via_pyav(media_path: Path) -> tuple[np.ndarray, int, int, float]:
    import av  # type: ignore

    with av.open(str(media_path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise LookupError("no_audio_stream")
        stream = audio_streams[0]
        start_sec = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.0
        chunks: list[np.ndarray] = []
        sr = int(stream.rate or 16000)
        channels = int(stream.channels or 1)
        for frame in container.decode(audio=0):
            arr = frame.to_ndarray()
            if arr.ndim == 2 and arr.shape[0] == channels and arr.shape[0] != arr.shape[1]:
                arr = arr.T
            chunks.append(_pcm_to_float32(arr))
        if not chunks:
            raise ValueError("empty_audio_stream")
        combined = np.concatenate(chunks, axis=0)
        return combined, sr, channels, start_sec


def _load_via_ffmpeg(media_path: Path, ffmpeg_bin: str) -> tuple[np.ndarray, int, int, float]:
    has_audio, start_sec = _probe_audio_start_time(media_path, ffmpeg_bin)
    if has_audio is False:
        raise LookupError("no_audio_stream")

    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(media_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-f",
        "wav",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
    if proc.returncode != 0 or not proc.stdout:
        stderr = proc.stderr.decode("utf-8", errors="ignore").strip()
        if "does not contain any stream" in stderr or "Stream map" in stderr:
            raise LookupError("no_audio_stream")
        raise RuntimeError(stderr or f"ffmpeg exited with code {proc.returncode}")

    arr, sr, channels = _read_wav_bytes_or_path(proc.stdout)
    return arr, sr, channels, start_sec


def _hz_to_mel(freq_hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(freq_hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float,
    f_max: float,
) -> np.ndarray:
    """Create a Slaney-normalized triangular Mel filterbank `[n_mels, n_fft // 2 + 1]`."""
    nyquist = 0.5 * sample_rate
    upper_freq = min(float(f_max), nyquist)
    lower_freq = max(0.0, min(float(f_min), upper_freq - 1.0))

    mel_points = np.linspace(_hz_to_mel(lower_freq), _hz_to_mel(upper_freq), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    fft_freqs = np.linspace(0.0, nyquist, n_fft // 2 + 1)

    filterbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        up = (fft_freqs - f_left) / (f_center - f_left) if f_center > f_left else np.zeros_like(fft_freqs)
        down = (f_right - fft_freqs) / (f_right - f_center) if f_right > f_center else np.zeros_like(fft_freqs)
        tri = np.maximum(0.0, np.minimum(up, down))
        enorm = 2.0 / max(f_right - f_left, 1e-12)
        filterbank[m] = (tri * enorm).astype(np.float32)

    return filterbank


def compute_log_mel_spectrogram(
    waveform: np.ndarray,
    config: AudioPreprocessingConfig | None = None,
    start_time_sec: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Log-Mel spectrogram `[n_mels, T_mel]` and frame timestamps `[T_mel]`."""
    cfg = config or AudioPreprocessingConfig()
    if waveform.size == 0:
        return np.zeros((cfg.n_mels, 0), dtype=np.float32), np.empty((0,), dtype=np.float64)

    n_fft = cfg.n_fft
    hop = cfg.hop_length
    win_len = min(cfg.win_length, n_fft)

    pad = n_fft // 2
    padded = np.pad(waveform.astype(np.float32, copy=False), (pad, pad), mode="reflect" if waveform.size > pad else "constant")
    if padded.size < n_fft:
        padded = np.pad(padded, (0, n_fft - padded.size), mode="constant")

    n_frames = 1 + (padded.size - n_fft) // hop
    strides = (padded.strides[0] * hop, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, n_fft),
        strides=strides,
        writeable=False,
    )

    window = np.zeros(n_fft, dtype=np.float32)
    hann = np.hanning(win_len).astype(np.float32)
    offset = (n_fft - win_len) // 2
    window[offset : offset + win_len] = hann

    windowed = frames * window[None, :]
    spec = np.fft.rfft(windowed, n=n_fft, axis=1)
    power_spec = (np.abs(spec) ** 2).T.astype(np.float32)

    mel_fb = build_mel_filterbank(
        sample_rate=cfg.sample_rate,
        n_fft=n_fft,
        n_mels=cfg.n_mels,
        f_min=cfg.f_min,
        f_max=cfg.f_max,
    )
    mel_spec = np.matmul(mel_fb, power_spec)
    log_mel = 10.0 * np.log10(np.maximum(mel_spec, 1e-10))
    max_db = float(np.max(log_mel)) if log_mel.size else 0.0
    log_mel = np.maximum(log_mel, max_db - cfg.top_db).astype(np.float32)

    timestamps = start_time_sec + (np.arange(n_frames, dtype=np.float64) * (hop / float(cfg.sample_rate)))
    return log_mel, timestamps


def _resample_mono(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr <= 0:
        raise ValueError(f"Invalid original sample rate: {orig_sr}")
    if orig_sr == target_sr or waveform.size == 0:
        return waveform.astype(np.float32, copy=False)
    g = math.gcd(orig_sr, target_sr)
    return signal.resample_poly(waveform.astype(np.float64), target_sr // g, orig_sr // g).astype(np.float32)


def extract_audio_features(
    media_path: Path | str,
    config: AudioPreprocessingConfig | None = None,
    audio_override_path: Path | str | None = None,
) -> ExtractedAudio:
    """Extract mono 16 kHz audio and Log-Mel spectrograms from `audio_override_path` or `media_path`."""
    cfg = config or AudioPreprocessingConfig()
    target_path = Path(audio_override_path if audio_override_path is not None else media_path).expanduser().resolve()
    warnings: list[str] = []

    if not target_path.is_file():
        return ExtractedAudio(
            waveform=np.empty((0,), dtype=np.float32),
            sample_rate=cfg.sample_rate,
            original_sample_rate=0,
            original_channels=0,
            start_time_sec=0.0,
            duration_sec=0.0,
            log_mel=np.zeros((cfg.n_mels, 0), dtype=np.float32),
            mel_timestamps_sec=np.empty((0,), dtype=np.float64),
            audio_available=False,
            backend_used="none",
            error=f"Audio/media file not found: {target_path}",
        )

    raw_arr: np.ndarray | None = None
    orig_sr = 0
    orig_channels = 0
    start_sec = 0.0
    backend_used = "none"
    failure_reason: str | None = None

    ext = target_path.suffix.lower()
    if ext == ".wav":
        try:
            raw_arr, orig_sr, orig_channels = _read_wav_bytes_or_path(target_path)
            backend_used = "scipy_wav"
        except Exception as exc:
            failure_reason = f"wav_read_error: {exc}"
    else:
        if cfg.backend in ("auto", "av", "pyav"):
            try:
                raw_arr, orig_sr, orig_channels, start_sec = _load_via_pyav(target_path)
                backend_used = "pyav"
            except ImportError:
                pass
            except LookupError as exc:
                failure_reason = str(exc)
            except Exception as exc:
                warnings.append(f"PyAV audio decode failed ({exc}).")

        if raw_arr is None and failure_reason != "no_audio_stream" and cfg.backend in ("auto", "ffmpeg"):
            ffmpeg_bin = _resolve_ffmpeg(cfg.ffmpeg_path)
            if ffmpeg_bin is not None:
                try:
                    raw_arr, orig_sr, orig_channels, start_sec = _load_via_ffmpeg(target_path, ffmpeg_bin)
                    backend_used = "ffmpeg"
                except LookupError as exc:
                    failure_reason = str(exc)
                except Exception as exc:
                    warnings.append(f"FFmpeg audio decode failed ({exc}).")
                    failure_reason = f"ffmpeg_error: {exc}"

        companion_wav = target_path.with_suffix(".wav")
        if raw_arr is None and companion_wav.is_file():
            try:
                raw_arr, orig_sr, orig_channels = _read_wav_bytes_or_path(companion_wav)
                backend_used = "companion_wav"
                failure_reason = None
                warnings.append(f"Loaded audio from companion WAV: {companion_wav.name}")
            except Exception as exc:
                warnings.append(f"Companion WAV read failed ({exc}).")

        if raw_arr is None and failure_reason is None:
            failure_reason = "audio_backend_unavailable"
            warnings.append("No container audio decoder (ffmpeg/pyav) available and no companion .wav found.")

    if raw_arr is None or raw_arr.size == 0:
        return ExtractedAudio(
            waveform=np.empty((0,), dtype=np.float32),
            sample_rate=cfg.sample_rate,
            original_sample_rate=orig_sr,
            original_channels=orig_channels,
            start_time_sec=start_sec,
            duration_sec=0.0,
            log_mel=np.zeros((cfg.n_mels, 0), dtype=np.float32),
            mel_timestamps_sec=np.empty((0,), dtype=np.float64),
            audio_available=False,
            backend_used=backend_used,
            warnings=warnings,
            error=failure_reason or "empty_audio_stream",
        )

    mono = (
        np.mean(raw_arr, axis=1, dtype=np.float32)
        if (raw_arr.ndim == 2 and cfg.mono)
        else (raw_arr[:, 0].astype(np.float32) if raw_arr.ndim == 2 else raw_arr.astype(np.float32, copy=False))
    )
    resampled = _resample_mono(mono, orig_sr=orig_sr, target_sr=cfg.sample_rate)

    max_samples = int(round(cfg.max_duration_sec * cfg.sample_rate))
    if resampled.size > max_samples:
        resampled = resampled[:max_samples]

    if resampled.size == 0:
        return ExtractedAudio(
            waveform=np.empty((0,), dtype=np.float32),
            sample_rate=cfg.sample_rate,
            original_sample_rate=orig_sr,
            original_channels=orig_channels,
            start_time_sec=start_sec,
            duration_sec=0.0,
            log_mel=np.zeros((cfg.n_mels, 0), dtype=np.float32),
            mel_timestamps_sec=np.empty((0,), dtype=np.float64),
            audio_available=False,
            backend_used=backend_used,
            warnings=warnings,
            error="empty_after_truncation",
        )

    raw_rms = float(np.sqrt(np.mean(np.square(resampled, dtype=np.float64))))
    raw_peak = float(np.max(np.abs(resampled)))
    raw_clipping = float(np.mean(np.abs(resampled) >= 0.99))

    waveform = (resampled / raw_peak).astype(np.float32) if (cfg.normalize_audio and raw_peak > 1e-6) else resampled
    log_mel, mel_ts = compute_log_mel_spectrogram(waveform, config=cfg, start_time_sec=start_sec)
    duration_sec = float(waveform.size / float(cfg.sample_rate))

    return ExtractedAudio(
        waveform=waveform,
        sample_rate=cfg.sample_rate,
        original_sample_rate=orig_sr,
        original_channels=orig_channels,
        start_time_sec=start_sec,
        duration_sec=duration_sec,
        log_mel=log_mel,
        mel_timestamps_sec=mel_ts,
        raw_rms=raw_rms,
        raw_peak=raw_peak,
        raw_clipping_ratio=raw_clipping,
        audio_available=True,
        backend_used=backend_used,
        warnings=warnings,
    )
