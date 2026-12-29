"""Final integration tests for VCapAV inference pipeline, explainability, reports, and UI."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from deepshield.config import (  # noqa: E402
    AudioModelConfig,
    FusionModelConfig,
    SyncModelConfig,
    TrainingConfig,
    VisualModelConfig,
)
from deepshield.data.labels import VCapAVCategory  # noqa: E402
from deepshield.inference.analyzer import DeepShieldAnalyzer, discover_checkpoints  # noqa: E402
from deepshield.inference.report import save_analysis_reports  # noqa: E402
from deepshield.inference.video_pipeline import VideoValidationError  # noqa: E402
from deepshield.training.train_audio import train_audio_model  # noqa: E402
from deepshield.training.train_fusion import train_fusion_model  # noqa: E402
from deepshield.training.train_visual import train_visual_model  # noqa: E402
from tests.test_preprocessing import _write_synthetic_avi, _write_synthetic_wav  # noqa: E402
from tests.test_training import _setup_cached_project  # noqa: E402


class TestInferencePipelineAndDashboard(unittest.TestCase):
    def test_end_to_end_inference_scenarios_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg, manifest_path, cache_root = _setup_cached_project(tmp_path)

            v_cfg = VisualModelConfig(
                variant="cnn_gru",
                backbone="builtin_xception",
                pretrained=False,
                embedding_dim=32,
                gru_hidden_size=16,
                gru_num_layers=1,
            )
            a_cfg = AudioModelConfig(
                variant="audio_cnn", n_mels=32, base_channels=16, embedding_dim=32
            )
            s_cfg = SyncModelConfig(
                n_mels=32, embedding_dim=32, hidden_dim=32, shift_min_frames=5, shift_max_frames=12
            )
            t_cfg = TrainingConfig(
                epochs=1,
                batch_size=2,
                learning_rate=1e-3,
                early_stopping_patience=1,
                device="cpu",
                seed=42,
            )

            vis_res = train_visual_model(
                cfg, manifest_path, cache_root, visual_config=v_cfg, training_config=t_cfg
            )
            aud_res = train_audio_model(
                cfg, manifest_path, cache_root, audio_config=a_cfg, training_config=t_cfg
            )
            ragmf_res = train_fusion_model(
                cfg,
                manifest_path,
                cache_root,
                visual_config=v_cfg,
                audio_config=a_cfg,
                sync_config=s_cfg,
                fusion_config=FusionModelConfig(
                    fusion_type="ragmf", num_classes=5, fusion_dim=32, hidden_dim=32
                ),
                training_config=t_cfg,
                visual_checkpoint=vis_res["checkpoint_path"],
                audio_checkpoint=aud_res["checkpoint_path"],
            )

            discovered = discover_checkpoints(cfg.paths.checkpoints_dir)
            self.assertGreaterEqual(len(discovered["fusion"]), 1)
            self.assertGreaterEqual(len(discovered["visual"]), 1)
            self.assertGreaterEqual(len(discovered["audio"]), 1)

            analyzer = DeepShieldAnalyzer.from_checkpoints_dir(
                checkpoints_dir=cfg.paths.checkpoints_dir,
                project_config=cfg,
                device="cpu",
            )

            valid_categories = tuple(c.value for c in VCapAVCategory)
            test_videos_dir = tmp_path / "test_videos"
            for label_tag in valid_categories[:2]:
                vid = test_videos_dir / f"sample_{label_tag}.avi"
                _write_synthetic_avi(vid, fps=12.0, duration_sec=1.5, width=160, height=120)
                _write_synthetic_wav(vid.with_suffix(".wav"), sample_rate=16000, duration_sec=1.5, channels=1)

                result, artifacts = analyzer.analyze(vid)
                self.assertIn(result.predicted_class, valid_categories)
                self.assertAlmostEqual(sum(result.class_probabilities.values()), 1.0, places=3)
                self.assertTrue(result.quality.audio_available)
                self.assertGreater(len(result.exploratory_windows), 0)
                self.assertTrue(all(w.exploratory for w in result.exploratory_windows))
                self.assertIsNotNone(artifacts.gradcam_overlays_rgb)
                self.assertIsNotNone(artifacts.spectrogram_rgb)

                saved = save_analysis_reports(result, artifacts, output_dir=tmp_path / "out_reports")
                self.assertTrue(saved["html"].is_file())
                self.assertTrue(saved["json"].is_file())
                self.assertTrue(saved["markdown"].is_file())
                html_txt = saved["html"].read_text(encoding="utf-8")
                self.assertIn("Model-Generated Evidence Notice", html_txt)
                self.assertIn("data:image/png;base64,", html_txt)
                json.loads(saved["json"].read_text(encoding="utf-8"))

            # Video with missing audio (e.g., T2V Kling output) -> audio & sync gates must be 0.0
            silent_vid = test_videos_dir / "missing_audio.avi"
            _write_synthetic_avi(silent_vid, fps=10.0, duration_sec=1.2, width=160, height=120)
            silent_res, _ = analyzer.analyze(silent_vid)
            self.assertFalse(silent_res.quality.audio_available)
            self.assertEqual(silent_res.modality_weights["audio"], 0.0)
            self.assertEqual(silent_res.modality_weights["sync"], 0.0)
            self.assertAlmostEqual(silent_res.modality_weights["visual"], 1.0, places=4)

            # Corrupt, empty, and unsupported files -> VideoValidationError
            unsupported = test_videos_dir / "notes.txt"
            unsupported.write_text("not a video", encoding="utf-8")
            with self.assertRaises(VideoValidationError):
                analyzer.analyze(unsupported)

            empty_vid = test_videos_dir / "empty.mp4"
            empty_vid.write_bytes(b"")
            with self.assertRaises(VideoValidationError):
                analyzer.analyze(empty_vid)

            corrupt_vid = test_videos_dir / "corrupt.mp4"
            corrupt_vid.write_bytes(b"corrupt-bytes-not-mp4")
            with self.assertRaises(VideoValidationError):
                analyzer.analyze(corrupt_vid)

            # Poor-quality blurred low-res media -> low quality metrics
            poor_vid = test_videos_dir / "poor_blurry.avi"
            _write_synthetic_avi(poor_vid, fps=8.0, duration_sec=1.0, width=64, height=64, blur=True)
            poor_res, _ = analyzer.analyze(poor_vid)
            self.assertLess(poor_res.quality.visual_quality_score, 0.6)

            # Different durations & resolutions
            hd_vid = test_videos_dir / "wide_320x240.avi"
            _write_synthetic_avi(hd_vid, fps=15.0, duration_sec=2.5, width=320, height=240)
            _write_synthetic_wav(hd_vid.with_suffix(".wav"), sample_rate=16000, duration_sec=2.5, channels=1)
            hd_res, _ = analyzer.analyze(hd_vid)
            self.assertEqual(hd_res.video_metadata.width, 320)
            self.assertEqual(hd_res.video_metadata.height, 240)
            self.assertGreaterEqual(len(hd_res.exploratory_windows), 2)

            # Independent visual+audio checkpoint late-fusion fallback mode
            indep_analyzer = DeepShieldAnalyzer(
                project_config=cfg,
                visual_checkpoint=vis_res["checkpoint_path"],
                audio_checkpoint=aud_res["checkpoint_path"],
                device="cpu",
            )
            indep_res, _ = indep_analyzer.analyze(hd_vid)
            self.assertEqual(indep_res.checkpoint_info["mode"], "independent_branches_late_fusion")
            self.assertIsNotNone(ragmf_res["checkpoint_path"])

    def test_streamlit_dashboard_renders_all_pages(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_path = _SRC_DIR / "deepshield" / "app" / "streamlit_app.py"
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.run()
        self.assertFalse(at.exception, f"Streamlit app raised exception: {at.exception}")
        self.assertTrue(len(at.title) >= 1)

        for page_name in (
            "Detailed Analysis",
            "Temporal Inspection",
            "Model and Project Information",
            "Video Analysis",
        ):
            at.sidebar.radio[0].set_value(page_name).run()
            self.assertFalse(
                at.exception, f"Page {page_name!r} raised exception: {at.exception}"
            )


if __name__ == "__main__":
    unittest.main()
