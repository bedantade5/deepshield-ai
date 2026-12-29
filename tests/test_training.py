"""End-to-end training, checkpointing, evaluation, and inference tests for VCapAV."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from deepshield.config import (  # noqa: E402
    AudioModelConfig,
    AudioPreprocessingConfig,
    PreprocessingConfig,
    ProjectConfig,
    SynchronizationConfig,
    TrainingConfig,
    VideoPreprocessingConfig,
    VisualModelConfig,
    load_config,
)
from deepshield.data.manifest import build_manifest, save_manifest  # noqa: E402
from deepshield.data.schema import SplitName  # noqa: E402
from deepshield.data.splitting import create_splits  # noqa: E402
from deepshield.preprocessing.cache import (  # noqa: E402
    resolve_cache_root,
    run_preprocessing_pipeline,
)
from deepshield.training.train_audio import (  # noqa: E402
    predict_audio_from_checkpoint,
    train_audio_model,
)
from deepshield.training.train_visual import (  # noqa: E402
    compare_visual_frame_vs_temporal,
    predict_visual_from_checkpoint,
)
from tests.test_preprocessing import _write_synthetic_avi, _write_synthetic_wav  # noqa: E402


def _create_balanced_ten_source_vcapav(root: Path) -> None:
    """Create 10 distinct source IDs (2 per VCapAV category) for leakage-free splits."""
    for idx in range(1, 11):
        sid = f"src{idx:03d}_000010"
        if idx in (1, 6):
            # BONAFIDE
            vid = root / "BONAFIDE" / f"{sid}.avi"
            _write_synthetic_avi(vid, fps=8.0, duration_sec=1.0, width=96, height=96)
            _write_synthetic_wav(vid.with_suffix(".wav"), sample_rate=16000, duration_sec=1.0, channels=1)
        elif idx in (2, 7):
            # SYNTHETIC_AUDIO_T2A
            vid = root / "VGGsound_video" / f"{sid}.avi"
            _write_synthetic_avi(vid, fps=8.0, duration_sec=1.0, width=96, height=96)
            _write_synthetic_wav(
                root / "SYNTHETIC_AUDIO_T2A" / "audiocraft" / f"{sid}.wav",
                sample_rate=16000,
                duration_sec=1.0,
                channels=1,
            )
        elif idx in (3, 8):
            # SYNTHETIC_AUDIO_V2A
            vid = root / "VGGsound_video" / f"{sid}.avi"
            _write_synthetic_avi(vid, fps=8.0, duration_sec=1.0, width=96, height=96)
            _write_synthetic_wav(
                root / "SYNTHETIC_AUDIO_V2A" / "V2A_mapper" / f"{sid}.wav",
                sample_rate=16000,
                duration_sec=1.0,
                channels=1,
            )
        elif idx in (4, 9):
            # SYNTHETIC_VIDEO_T2V
            vid = root / "T2V_Kling" / f"{sid}.avi"
            _write_synthetic_avi(vid, fps=8.0, duration_sec=1.0, width=96, height=96)
            _write_synthetic_wav(
                root / "BONAFIDE" / f"{sid}.wav",
                sample_rate=16000,
                duration_sec=1.0,
                channels=1,
            )
        else:
            # SYNTHETIC_AV
            vid = root / "SYNTHETIC_AV" / f"{sid}.avi"
            _write_synthetic_avi(vid, fps=8.0, duration_sec=1.0, width=96, height=96)
            _write_synthetic_wav(
                vid.with_suffix(".wav"),
                sample_rate=16000,
                duration_sec=1.0,
                channels=1,
            )


def _setup_cached_project(tmp_path: Path) -> tuple[ProjectConfig, Path, Path]:
    dataset_root = tmp_path / "VCapAV"
    _create_balanced_ten_source_vcapav(dataset_root)

    samples, _ = build_manifest(dataset_root)
    split_samples, audit = create_splits(samples)
    assert audit.leakage_free

    # Ensure train covers all 5 classes and val/test both have real+synthetic visual & audio
    split_by_source = {
        "src001_000010": SplitName.TRAIN,  # BONAFIDE
        "src002_000010": SplitName.TRAIN,  # T2A
        "src003_000010": SplitName.TRAIN,  # V2A
        "src004_000010": SplitName.TRAIN,  # T2V
        "src005_000010": SplitName.TRAIN,  # AV
        "src006_000010": SplitName.TRAIN,  # BONAFIDE
        "src007_000010": SplitName.VAL,    # T2A (real vid, synth aud)
        "src009_000010": SplitName.VAL,    # T2V (synth vid, real aud)
        "src008_000010": SplitName.TEST,   # V2A (real vid, synth aud)
        "src010_000010": SplitName.TEST,   # AV (synth vid, synth aud)
    }
    reassigned = [
        s.model_copy(update={"split": split_by_source[s.source_id]})
        for s in split_samples
        if s.source_id in split_by_source
    ]

    manifest_path = tmp_path / "splits.csv"
    save_manifest(reassigned, manifest_path)

    pre_cfg = PreprocessingConfig(
        video=VideoPreprocessingConfig(
            target_fps=4.0,
            max_frames_per_video=4,
            frame_size=(64, 64),
        ),
        audio=AudioPreprocessingConfig(
            sample_rate=16000,
            max_duration_sec=1.0,
            n_mels=32,
            n_fft=512,
            win_length=512,
            hop_length=256,
        ),
        synchronization=SynchronizationConfig(
            window_sec=0.5,
            stride_sec=0.5,
            max_windows=2,
        ),
    )
    cache_root = resolve_cache_root(
        preprocessing_config=pre_cfg,
        processed_dir=tmp_path / "processed",
    )
    run_preprocessing_pipeline(
        samples=reassigned,
        dataset_root=dataset_root,
        cache_root=cache_root,
        config=pre_cfg,
    )

    cfg = load_config(project_root=_REPO_ROOT, dataset_root=dataset_root)
    cfg.preprocessing = pre_cfg
    cfg.paths = cfg.paths.model_copy(
        update={
            "checkpoints_dir": tmp_path / "artifacts" / "checkpoints",
            "logs_dir": tmp_path / "artifacts" / "logs",
            "predictions_dir": tmp_path / "artifacts" / "predictions",
            "reports_dir": tmp_path / "artifacts" / "reports",
        }
    )
    return cfg, manifest_path, cache_root


class TestTrainingPipelines(unittest.TestCase):
    def test_visual_frame_cnn_vs_cnn_gru_comparison_and_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg, manifest_path, cache_root = _setup_cached_project(tmp_path)

            vis_cfg = VisualModelConfig(
                backbone="builtin_xception",
                pretrained=False,
                embedding_dim=32,
                gru_hidden_size=16,
                gru_num_layers=1,
            )
            train_cfg = TrainingConfig(
                epochs=2,
                batch_size=2,
                learning_rate=1e-3,
                scheduler="cosine",
                early_stopping_patience=2,
                device="cpu",
                seed=42,
            )

            res = compare_visual_frame_vs_temporal(
                project_config=cfg,
                manifest_path=manifest_path,
                cache_root=cache_root,
                base_visual_config=vis_cfg,
                training_config=train_cfg,
            )
            self.assertEqual(len(res["comparison"]), 2)
            self.assertTrue((cfg.paths.reports_dir / "visual_comparison.json").is_file())

            for key in ("frame_cnn", "cnn_gru"):
                ckpt_path = Path(res[key]["checkpoint_path"])
                self.assertTrue(ckpt_path.is_file())
                self.assertTrue(Path(res[key]["history_csv_path"]).is_file())
                self.assertIn("roc_auc", res[key]["test_metrics"])
                self.assertIn("balanced_accuracy", res[key]["test_metrics"])
                self.assertIn("confusion_matrix", res[key]["test_metrics"])

                infer = predict_visual_from_checkpoint(
                    ckpt_path,
                    scene_frames=torch.rand(1, 4, 3, 64, 64),
                    visual_mask=torch.ones((1, 4), dtype=torch.bool),
                    device="cpu",
                )
                self.assertEqual(len(infer["probabilities"]), 1)
                self.assertGreaterEqual(infer["probabilities"][0], 0.0)
                self.assertLessEqual(infer["probabilities"][0], 1.0)

    def test_audio_cnn_training_and_inference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg, manifest_path, cache_root = _setup_cached_project(tmp_path)

            aud_cfg = AudioModelConfig(
                variant="audio_cnn",
                n_mels=32,
                base_channels=16,
                embedding_dim=32,
            )
            train_cfg = TrainingConfig(
                epochs=3,
                batch_size=2,
                learning_rate=1e-3,
                scheduler="plateau",
                early_stopping_patience=2,
                device="cpu",
                seed=42,
            )

            res = train_audio_model(
                project_config=cfg,
                manifest_path=manifest_path,
                cache_root=cache_root,
                audio_config=aud_cfg,
                training_config=train_cfg,
            )
            ckpt_path = Path(res["checkpoint_path"])
            self.assertTrue(ckpt_path.is_file())
            self.assertTrue(Path(res["history_csv_path"]).is_file())
            self.assertIsNotNone(res["test_metrics"])
            self.assertIn("pr_auc", res["test_metrics"])
            self.assertIn("macro_f1", res["test_metrics"])
            self.assertTrue((cfg.paths.predictions_dir / "audio_audio_cnn_test.csv").is_file())

            infer = predict_audio_from_checkpoint(
                ckpt_path,
                inputs=torch.randn(1, 1, 32, 64),
                mask=torch.ones((1, 64), dtype=torch.bool),
                device="cpu",
            )
            self.assertEqual(len(infer["probabilities"]), 1)
            self.assertIn(infer["predictions"][0], (0, 1))


if __name__ == "__main__":
    unittest.main()
