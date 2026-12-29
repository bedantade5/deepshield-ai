"""Automated tests for VCapAV comparative experiments, robustness, generalization, and plots."""

from __future__ import annotations

import csv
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
    ExperimentConfig,
    SyncModelConfig,
    TrainingConfig,
    VisualModelConfig,
)
from deepshield.data.manifest import load_manifest  # noqa: E402
from deepshield.evaluation.experiments import run_research_experiments  # noqa: E402
from deepshield.evaluation.generalization import prepare_generator_holdout_splits  # noqa: E402
from tests.test_training import _setup_cached_project  # noqa: E402


class TestResearchExperiments(unittest.TestCase):
    def test_generator_holdout_and_missing_generator_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _, manifest_path, _ = _setup_cached_project(tmp_path)
            samples = load_manifest(manifest_path)

            # Force all non-bonafide clips to a single generator -> ineligible
            single_gen = [
                s if s.label.value == "BONAFIDE" else s.model_copy(update={"video_generator": "real", "audio_generator": "only_one"})
                for s in samples
            ]
            holdout_none, info_none = prepare_generator_holdout_splits(single_gen)
            self.assertIsNone(holdout_none)
            self.assertFalse(info_none["eligible"])

            # Distinct VCapAV audio/video generators -> eligible generator holdout without leakage
            gens = ["audioLDM1", "audiocraft", "V2A_mapper"]
            annotated = []
            idx = 0
            for s in samples:
                if s.label.value == "BONAFIDE":
                    annotated.append(s)
                else:
                    annotated.append(s.model_copy(update={"audio_generator": gens[idx % len(gens)], "video_generator": "real"}))
                    idx += 1

            holdout_samples, info_ok = prepare_generator_holdout_splits(
                annotated, holdout_generator="audiocraft", seed=42
            )
            self.assertTrue(info_ok["eligible"])
            self.assertEqual(info_ok["holdout_generator"], "audiocraft")
            assert holdout_samples is not None
            train_gens = {
                s.audio_generator for s in holdout_samples if s.split and s.split.value == "train"
            }
            self.assertNotIn("audiocraft", train_gens)

    def test_full_research_experiment_suite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg, manifest_path, cache_root = _setup_cached_project(tmp_path)
            cfg.paths = cfg.paths.model_copy(
                update={"figures_dir": tmp_path / "artifacts" / "figures"}
            )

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
                monitor_metric="val_macro_f1",
                device="cpu",
                seed=42,
            )
            e_cfg = ExperimentConfig(
                jpeg_qualities=[70],
                resolution_scales=[0.5],
                audio_snr_dbs=[10.0],
                desync_shifts_sec=[0.5],
                calibration_bins=5,
                max_error_examples=5,
            )

            summary = run_research_experiments(
                project_config=cfg,
                manifest_path=manifest_path,
                cache_root=cache_root,
                visual_config=v_cfg,
                audio_config=a_cfg,
                sync_config=s_cfg,
                training_config=t_cfg,
                experiment_config=e_cfg,
            )

            self.assertEqual(len(summary["ablation_table"]), 7)
            self.assertEqual(summary["robustness_conditions"], 10)

            reports_dir = cfg.paths.reports_dir
            figures_dir = cfg.paths.figures_dir

            self.assertTrue((reports_dir / "ablation_table.csv").is_file())
            self.assertTrue((reports_dir / "ablation_summary.json").is_file())
            self.assertTrue((reports_dir / "robustness_results.json").is_file())
            self.assertTrue((reports_dir / "generalization_report.json").is_file())
            self.assertTrue((reports_dir / "ragmf_full_error_analysis.json").is_file())
            self.assertTrue((reports_dir / "ragmf_full_error_analysis.md").is_file())
            self.assertTrue((reports_dir / "research_suite_summary.json").is_file())

            with (reports_dir / "ablation_table.csv").open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            exp_names = [r["experiment"] for r in rows]
            self.assertEqual(
                exp_names,
                [
                    "visual_only",
                    "audio_only",
                    "late_fusion",
                    "concat_fusion",
                    "ragmf_no_sync",
                    "ragmf_no_quality_gating",
                    "ragmf_full",
                ],
            )

            for fig_name in (
                "model_comparison.png",
                "robustness_curves.png",
                "ragmf_confusion_matrix.png",
                "ragmf_calibration.png",
                "ragmf_roc_curves.png",
                "ragmf_pr_curves.png",
                "ragmf_gate_weights.png",
            ):
                fig_path = figures_dir / fig_name
                self.assertTrue(fig_path.is_file(), f"Missing figure: {fig_name}")
                self.assertGreater(fig_path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
