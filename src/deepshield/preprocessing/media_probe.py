"""Media stream probing utilities for video and audio metadata inspection."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2


@dataclass(frozen=True)
class MediaProbeResult:
    """Container and stream metadata extracted from a media file."""

    path: str
    exists: bool
    has_video: bool = False
    has_audio: bool = False
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frame_count: int = 0
    video_duration_sec: float = 0.0
    video_start_time_sec: float = 0.0
    audio_sample_rate: int = 0
    audio_channels: int = 0
    audio_duration_sec: float = 0.0
    audio_start_time_sec: float = 0.0
    video_codec: str | None = None
    audio_codec: str | None = None
    probe_backend: str = "opencv"
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


def _resolve_ffprobe(ffmpeg_path: str | None = None) -> str | None:
    if ffmpeg_path:
        ff_path = Path(ffmpeg_path)
        candidate = ff_path.parent / ("ffprobe.exe" if ff_path.suffix.lower() == ".exe" else "ffprobe")
        if candidate.is_file():
            return str(candidate)
    return shutil.which("ffprobe")


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_rate(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_f = _safe_float(den, 0.0)
        return _safe_float(num, 0.0) / den_f if den_f > 0 else 0.0
    return _safe_float(rate_str, 0.0)


def probe_media(
    media_path: Path | str,
    ffmpeg_path: str | None = None,
) -> MediaProbeResult:
    """Inspect video and audio streams without modifying source media.

    Uses `ffprobe` when available for accurate stream start timestamps and codecs,
    and falls back cleanly to OpenCV (`cv2.VideoCapture`) + companion WAV check when
    `ffprobe` is absent.
    """
    path = Path(media_path).expanduser().resolve()
    if not path.is_file():
        return MediaProbeResult(
            path=str(path),
            exists=False,
            error=f"File not found: {path}",
        )

    warnings: list[str] = []
    ffprobe_bin = _resolve_ffprobe(ffmpeg_path)

    if ffprobe_bin is not None:
        cmd = [
            ffprobe_bin,
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
            if proc.returncode == 0:
                payload = json.loads(proc.stdout or "{}")
                streams = payload.get("streams", [])
                fmt = payload.get("format", {})
                v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
                a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

                fmt_dur = _safe_float(fmt.get("duration"), 0.0)
                fps = (
                    _parse_rate(v_stream.get("avg_frame_rate"))
                    or _parse_rate(v_stream.get("r_frame_rate"))
                    if v_stream
                    else 0.0
                )
                v_dur = _safe_float(v_stream.get("duration"), fmt_dur) if v_stream else 0.0
                a_dur = _safe_float(a_stream.get("duration"), fmt_dur) if a_stream else 0.0
                nb_frames = (
                    int(_safe_float(v_stream.get("nb_frames"), 0.0))
                    if v_stream and v_stream.get("nb_frames")
                    else int(round(v_dur * fps)) if v_dur > 0 and fps > 0 else 0
                )

                return MediaProbeResult(
                    path=str(path),
                    exists=True,
                    has_video=v_stream is not None,
                    has_audio=a_stream is not None,
                    width=int(v_stream.get("width", 0)) if v_stream else 0,
                    height=int(v_stream.get("height", 0)) if v_stream else 0,
                    fps=fps,
                    frame_count=nb_frames,
                    video_duration_sec=v_dur,
                    video_start_time_sec=_safe_float(v_stream.get("start_time"), 0.0) if v_stream else 0.0,
                    audio_sample_rate=int(_safe_float(a_stream.get("sample_rate"), 0.0)) if a_stream else 0,
                    audio_channels=int(a_stream.get("channels", 0)) if a_stream else 0,
                    audio_duration_sec=a_dur,
                    audio_start_time_sec=_safe_float(a_stream.get("start_time"), 0.0) if a_stream else 0.0,
                    video_codec=v_stream.get("codec_name") if v_stream else None,
                    audio_codec=a_stream.get("codec_name") if a_stream else None,
                    probe_backend="ffprobe",
                    warnings=warnings,
                )
            warnings.append(f"ffprobe failed ({proc.returncode}); falling back to OpenCV.")
        except Exception as exc:
            warnings.append(f"ffprobe error ({exc}); falling back to OpenCV.")
    else:
        warnings.append("ffprobe not available; audio stream metadata requires ffmpeg/ffprobe or WAV input.")

    # OpenCV fallback for video stream inspection
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return MediaProbeResult(
            path=str(path),
            exists=True,
            has_video=False,
            has_audio=False,
            probe_backend="opencv",
            warnings=warnings,
            error=f"OpenCV could not open video container: {path}",
        )

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    duration = (frame_count / fps) if (fps > 0 and frame_count > 0) else 0.0
    companion_wav = path.with_suffix(".wav")
    has_wav = companion_wav.is_file()

    return MediaProbeResult(
        path=str(path),
        exists=True,
        has_video=width > 0 and height > 0,
        has_audio=has_wav,
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        video_duration_sec=duration,
        audio_duration_sec=duration if has_wav else 0.0,
        probe_backend="opencv",
        warnings=warnings,
    )
