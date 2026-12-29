"""Automated tests for scene video/audio extraction, sync, quality metrics, and cache."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from scipy.io import wavfile

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from deepshield.config import (  # noqa: E402
    AudioPreprocessingConfig,
    PreprocessingConfig,
    SynchronizationConfig,
    VideoPreprocessingConfig,
)
from deepshield.data.labels import VCapAVCategory  # noqa: E402
from deepshield.data.schema import (  # noqa: E402
    DatasetSample,
    GroupIdSource,
    SplitName,
    StorageMode,
)
from deepshield.preprocessing.audio import extract_audio_features  # noqa: E402
from deepshield.preprocessing.cache import (  # noqa: E402
    compute_preprocessing_fingerprint,
    load_processed_sample,
    preprocess_sample,
    save_processed_sample,
)
from deepshield.preprocessing.media_probe import probe_media  # noqa: E402
from deepshield.preprocessing.quality import assess_modality_quality  # noqa: E402
from deepshield.preprocessing.synchronization import align_audio_video_windows  # noqa: E402
from deepshield.preprocessing.video import decode_video_frames  # noqa: E402


def _write_synthetic_avi(
    path: Path,
    fps: float = 24.0,
    duration_sec: float = 2.0,
    width: int = 160,
    height: int = 120,
    blur: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(round(fps * duration_sec))
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {path}")
    try:
        for i in range(n_frames):
            frame = np.full((height, width, 3), 35, dtype=np.uint8)
            # Draw rich moving environmental scene geometry (horizon, moving vehicle/object bars)
            cv2.rectangle(frame, (0, height // 2), (width, height), (70, 95, 70), -1)
            x_pos = int((i * 7) % max(20, width - 30))
            cv2.rectangle(frame, (x_pos, height // 2 - 24), (x_pos + 28, height // 2), (210, 130, 50), -1)
            cv2.circle(frame, (width - 25, 22), 12, (230, 220, 120), -1)
            if blur:
                frame = cv2.GaussianBlur(frame, (15, 15), 5.0)
            writer.write(frame)
    finally:
        writer.release()


def _write_synthetic_wav(
    path: Path,
    sample_rate: int = 44100,
    duration_sec: float = 2.0,
    channels: int = 2,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, duration_sec, int(round(sample_rate * duration_sec)), endpoint=False)
    sig = 0.4 * np.sin(2.0 * np.pi * 600.0 * t) + 0.2 * np.sin(2.0 * np.pi * 1400.0 * t)
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    if channels > 1:
        pcm = np.stack([pcm] * channels, axis=1)
    wavfile.write(str(path), sample_rate, pcm)


class TestSceneAudioAndQualityPipeline(unittest.TestCase):
    def test_scene_video_decoding_letterbox_and_motion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "clip.avi"
            _write_synthetic_avi(vid_path, fps=24.0, duration_sec=2.0, width=160, height=120)

            probe = probe_media(vid_path)
            self.assertTrue(probe.exists)
            self.assertTrue(probe.has_video)
            self.assertEqual(probe.width, 160)
            self.assertEqual(probe.height, 120)

            cfg = VideoPreprocessingConfig(
                target_fps=8.0,
                max_frames_per_video=64,
                frame_size=(112, 112),
                resize_mode="letterbox",
                compute_motion_features=True,
            )
            decoded = decode_video_frames(vid_path, config=cfg)
            self.assertTrue(decoded.valid)
            self.assertGreaterEqual(decoded.frames.shape[0], 15)
            self.assertLessEqual(decoded.frames.shape[0], 17)
            self.assertEqual(decoded.frames.shape[1:], (112, 112, 3))
            self.assertEqual(decoded.frame_motion.shape[0], decoded.frames.shape[0])
            self.assertGreater(float(np.mean(decoded.frame_motion)), 0.0)
            self.assertTrue(np.all(np.diff(decoded.timestamps_sec) > 0))
            self.assertEqual(decoded.unreadable_frames_count, 0)

    def test_corrupt_video_handled_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "corrupt.mp4"
            bad_path.write_bytes(b"not-a-valid-video-stream")

            decoded = decode_video_frames(bad_path)
            self.assertFalse(decoded.valid)
            self.assertEqual(decoded.frames.shape[0], 0)
            self.assertIsNotNone(decoded.error)

    def test_audio_mono_16k_resampling_and_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "clip.avi"
            _write_synthetic_avi(vid_path, fps=12.0, duration_sec=2.0)
            wav_path = Path(tmp) / "separate_env_audio.wav"
            _write_synthetic_wav(wav_path, sample_rate=44100, duration_sec=2.0, channels=2)

            cfg = AudioPreprocessingConfig(sample_rate=16000, n_mels=80, hop_length=256)
            extracted = extract_audio_features(vid_path, config=cfg, audio_override_path=wav_path)
            self.assertTrue(extracted.audio_available)
            self.assertEqual(extracted.sample_rate, 16000)
            self.assertEqual(extracted.original_sample_rate, 44100)
            self.assertEqual(extracted.original_channels, 2)
            self.assertEqual(extracted.waveform.ndim, 1)
            self.assertAlmostEqual(extracted.duration_sec, 2.0, delta=0.05)
            self.assertEqual(extracted.log_mel.shape[0], 80)
            self.assertEqual(extracted.log_mel.shape[1], extracted.mel_timestamps_sec.shape[0])
            self.assertTrue(np.all(np.diff(extracted.mel_timestamps_sec) > 0))

    def test_missing_audio_handled_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "silent.avi"
            _write_synthetic_avi(vid_path, fps=12.0, duration_sec=1.0)

            extracted = extract_audio_features(vid_path)
            self.assertFalse(extracted.audio_available)
            self.assertEqual(extracted.log_mel.shape[1], 0)
            self.assertIsNotNone(extracted.error)

    def test_sync_alignment_quality_and_cache_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cat_dir = Path(tmp) / "BONAFIDE"
            sharp_vid = cat_dir / "sharp.avi"
            blur_vid = cat_dir / "blur.avi"
            wav_path = cat_dir / "sharp.wav"
            _write_synthetic_avi(sharp_vid, fps=24.0, duration_sec=2.0, blur=False)
            _write_synthetic_avi(blur_vid, fps=24.0, duration_sec=2.0, blur=True)
            _write_synthetic_wav(wav_path, sample_rate=16000, duration_sec=2.0, channels=1)

            cfg = PreprocessingConfig(
                video=VideoPreprocessingConfig(target_fps=8.0, max_frames_per_video=32, frame_size=(112, 112)),
                audio=AudioPreprocessingConfig(sample_rate=16000),
                synchronization=SynchronizationConfig(window_sec=1.0, stride_sec=0.5),
            )
            sample = DatasetSample(
                sample_id="vcap_test001",
                relative_path="BONAFIDE/sharp.avi",
                storage_mode=StorageMode.LOCAL_FILE,
                source_id="sharp",
                video_source_id="sharp",
                video_member="BONAFIDE/sharp.avi",
                audio_member="BONAFIDE/sharp.wav",
                label=VCapAVCategory.BONAFIDE,
                label_id=0,
                video_is_synthetic=False,
                audio_is_synthetic=False,
                is_synthetic=False,
                authenticity="bonafide",
                source_category="BONAFIDE",
                label_source="local_directory_structure",
                group_id="vsrc:sharp",
                group_id_source=GroupIdSource.VIDEO_SOURCE_ID,
                split=SplitName.TRAIN,
            )

            sharp_proc = preprocess_sample(sample, dataset_root=tmp, config=cfg)
            self.assertTrue(sharp_proc.valid)
            self.assertTrue(sharp_proc.audio_available)
            self.assertEqual(sharp_proc.scene_frames.shape[1:], (112, 112, 3))
            self.assertGreater(sharp_proc.window_timestamps_sec.shape[0], 0)
            self.assertTrue(bool(np.any(sharp_proc.window_valid_mask)))
            self.assertEqual(sharp_proc.quality.to_feature_vector().shape, (8,))

            blur_sample = sample.model_copy(
                update={
                    "sample_id": "vcap_blur",
                    "relative_path": "BONAFIDE/blur.avi",
                    "video_member": "BONAFIDE/blur.avi",
                    "audio_member": None,
                }
            )
            blur_proc = preprocess_sample(blur_sample, dataset_root=tmp, config=cfg)
            self.assertGreater(
                sharp_proc.quality.mean_blur_laplacian,
                blur_proc.quality.mean_blur_laplacian,
            )
            self.assertEqual(blur_proc.quality.audio_quality_score, 0.0)

            cache_file = Path(tmp) / "cache" / "vcap_test001.npz"
            save_processed_sample(sharp_proc, cache_file)
            loaded = load_processed_sample(cache_file)
            self.assertEqual(loaded.sample_id, sharp_proc.sample_id)
            self.assertTrue(np.array_equal(loaded.scene_frames, sharp_proc.scene_frames))
            self.assertTrue(np.allclose(loaded.log_mel, sharp_proc.log_mel))

            cfg_changed = cfg.model_copy(
                update={"video": cfg.video.model_copy(update={"target_fps": 4.0})}
            )
            self.assertNotEqual(
                compute_preprocessing_fingerprint(cfg),
                compute_preprocessing_fingerprint(cfg_changed),
            )

            sync = align_audio_video_windows(
                sharp_proc.video_timestamps_sec,
                sharp_proc.mel_timestamps_sec,
                sync_config=cfg.synchronization,
                video_config=cfg.video,
                audio_config=cfg.audio,
                audio_available=True,
            )
            self.assertGreaterEqual(len(sync.windows), 2)
            self.assertEqual(sync.window_mel_bounds.shape[1], 2)

            bad_file = Path(tmp) / "broken.avi"
            bad_file.write_bytes(b"broken")
            bad_decoded = decode_video_frames(bad_file)
            bad_audio = extract_audio_features(bad_file)
            q_bad = assess_modality_quality(bad_decoded, bad_audio)
            self.assertEqual(q_bad.visual_quality_score, 0.0)
            self.assertEqual(q_bad.audio_quality_score, 0.0)


if __name__ == "__main__":
    unittest.main()
