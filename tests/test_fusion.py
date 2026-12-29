"""Automated tests for VCapAV audio-visual correspondence, 5-class fusion heads, and training."""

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
    FusionModelConfig,
    SyncModelConfig,
    TrainingConfig,
    VisualModelConfig,
)
from deepshield.losses.multitask import MultitaskFusionLoss  # noqa: E402
from deepshield.losses.synchronization import SynchronizationLoss  # noqa: E402
from deepshield.models.fusion import (  # noqa: E402
    ConcatenationFusionHead,
    LateFusionClassifier,
    RAGMFFusionHead,
)
from deepshield.models.multitask_model import MultitaskMultimodalModel  # noqa: E402
from deepshield.models.sync_encoder import (  # noqa: E402
    AudioVisualSyncModel,
    shift_audio_temporally,
)
from deepshield.training.train_fusion import train_fusion_model  # noqa: E402
from deepshield.training.train_sync import train_sync_model  # noqa: E402
from tests.test_training import _setup_cached_project  # noqa: E402


class TestSyncAndFusionModules(unittest.TestCase):
    def test_sync_model_shift_pairs_and_loss(self) -> None:
        cfg = SyncModelConfig(n_mels=32, embedding_dim=64, hidden_dim=64)
        model = AudioVisualSyncModel(cfg)
        scenes = torch.rand(2, 4, 3, 64, 64)
        visual_mask = torch.ones((2, 4), dtype=torch.bool)
        mel = torch.randn(2, 1, 32, 40)
        audio_mask = torch.ones((2, 40), dtype=torch.bool)

        shifted_mel, shifted_mask = shift_audio_temporally(mel, audio_mask, shift_frames=12)
        self.assertEqual(shifted_mel.shape, mel.shape)
        self.assertFalse(torch.allclose(mel, shifted_mel))

        out_pos = model.forward_pair(scenes, mel, visual_mask, audio_mask)
        out_neg = model.forward_pair(scenes, shifted_mel, visual_mask, shifted_mask)
        logits = torch.cat([out_pos["logits"], out_neg["logits"]], dim=0)
        cos = torch.cat([out_pos["cosine_sim"], out_neg["cosine_sim"]], dim=0)
        targets = torch.tensor([1.0, 1.0, 0.0, 0.0])

        loss = SynchronizationLoss()(logits, targets, cosine_sim=cos)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_ragmf_respects_modality_availability_and_quality_gating(self) -> None:
        cfg = FusionModelConfig(fusion_type="ragmf", num_classes=5, fusion_dim=64, hidden_dim=64)
        ragmf = RAGMFFusionHead(visual_dim=32, audio_dim=32, sync_dim=32, config=cfg)

        vis_e = torch.randn(2, 32)
        aud_e = torch.randn(2, 32)
        sync_e = torch.randn(2, 32)
        qual = torch.rand(2, 8)
        vis_avail = torch.tensor([True, True])
        aud_avail = torch.tensor([True, False])

        out = ragmf(vis_e, aud_e, sync_e, qual, visual_available=vis_avail, audio_available=aud_avail)
        self.assertEqual(out["logits"].shape, (2, 5))
        weights = out["modality_weights"]
        self.assertEqual(weights.shape, (2, 3))
        self.assertAlmostEqual(float(weights[0].sum().item()), 1.0, places=5)
        self.assertAlmostEqual(float(weights[1, 0].item()), 1.0, places=5)
        self.assertAlmostEqual(float(weights[1, 1].item()), 0.0, places=5)
        self.assertAlmostEqual(float(weights[1, 2].item()), 0.0, places=5)

    def test_multitask_model_variants_and_loss(self) -> None:
        v_cfg = VisualModelConfig(
            variant="cnn_gru", backbone="builtin_xception", pretrained=False, embedding_dim=32, gru_hidden_size=16, gru_num_layers=1
        )
        a_cfg = AudioModelConfig(variant="audio_cnn", n_mels=32, base_channels=16, embedding_dim=32)
        s_cfg = SyncModelConfig(n_mels=32, embedding_dim=32, hidden_dim=32)

        for fusion_type in ("late", "concat", "ragmf"):
            f_cfg = FusionModelConfig(fusion_type=fusion_type, num_classes=5, fusion_dim=32, hidden_dim=32)
            model = MultitaskMultimodalModel(v_cfg, a_cfg, s_cfg, f_cfg)

            out = model(
                scene_frames=torch.rand(2, 4, 3, 64, 64),
                log_mel=torch.randn(2, 1, 32, 40),
                visual_mask=torch.ones((2, 4), dtype=torch.bool),
                audio_mask=torch.ones((2, 40), dtype=torch.bool),
                quality_vector=torch.rand(2, 8),
                visual_available=torch.tensor([True, True]),
                audio_available=torch.tensor([True, False]),
            )
            self.assertEqual(out["logits"].shape, (2, 5))
            self.assertEqual(out["visual_logits"].shape, (2, 1))
            self.assertEqual(out["audio_logits"].shape, (2, 1))
            self.assertEqual(out["modality_weights"].shape, (2, 3))

            loss_dict = MultitaskFusionLoss()(
                outputs=out,
                targets=torch.tensor([0, 4]),
                visual_targets=torch.tensor([0, 1]),
                audio_targets=torch.tensor([0, 1]),
                visual_available=torch.tensor([True, True]),
                audio_available=torch.tensor([True, False]),
            )
            loss_dict["total"].backward()

        late = LateFusionClassifier(FusionModelConfig(fusion_type="late", num_classes=5))
        late_out = late(torch.tensor([[2.0], [-2.0]]), torch.tensor([[-2.0], [2.0]]))
        self.assertEqual(int(torch.argmax(late_out["logits"][0]).item()), 3)  # SYNTHETIC_VIDEO_T2V
        self.assertIn(int(torch.argmax(late_out["logits"][1]).item()), (1, 2))  # SYNTHETIC_AUDIO_T2A/V2A

        concat = ConcatenationFusionHead(
            32, 32, 32, FusionModelConfig(fusion_type="concat", num_classes=5, fusion_dim=32, hidden_dim=32)
        )
        c_out = concat(torch.randn(2, 32), torch.randn(2, 32), torch.randn(2, 32))
        self.assertEqual(c_out["logits"].shape, (2, 5))


class TestSyncAndFusionTraining(unittest.TestCase):
    def test_train_sync_and_fusion_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg, manifest_path, cache_root = _setup_cached_project(tmp_path)

            v_cfg = VisualModelConfig(
                variant="cnn_gru", backbone="builtin_xception", pretrained=False, embedding_dim=32, gru_hidden_size=16, gru_num_layers=1
            )
            a_cfg = AudioModelConfig(variant="audio_cnn", n_mels=32, base_channels=16, embedding_dim=32)
            s_cfg = SyncModelConfig(n_mels=32, embedding_dim=32, hidden_dim=32, shift_min_frames=5, shift_max_frames=15)
            t_cfg = TrainingConfig(
                epochs=2, batch_size=2, learning_rate=1e-3, early_stopping_patience=2, device="cpu", seed=42
            )

            sync_res = train_sync_model(
                project_config=cfg,
                manifest_path=manifest_path,
                cache_root=cache_root,
                sync_config=s_cfg,
                training_config=t_cfg,
                only_bonafide_clips=False,
            )
            self.assertTrue(Path(sync_res["checkpoint_path"]).is_file())
            self.assertIsNotNone(sync_res["test_metrics"])

            ragmf_res = train_fusion_model(
                project_config=cfg,
                manifest_path=manifest_path,
                cache_root=cache_root,
                visual_config=v_cfg,
                audio_config=a_cfg,
                sync_config=s_cfg,
                fusion_config=FusionModelConfig(fusion_type="ragmf", num_classes=5, fusion_dim=32, hidden_dim=32),
                training_config=t_cfg,
                sync_checkpoint=sync_res["checkpoint_path"],
            )
            self.assertTrue(Path(ragmf_res["checkpoint_path"]).is_file())
            self.assertIsNotNone(ragmf_res["test_metrics"])
            self.assertIn("per_class", ragmf_res["test_metrics"])
            self.assertIn("ece", ragmf_res["test_calibration"])
            self.assertEqual(len(ragmf_res["mean_modality_weights"]), 3)


if __name__ == "__main__":
    unittest.main()
