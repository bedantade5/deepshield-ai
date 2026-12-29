"""Automated tests for visual/audio architectures, losses, and evaluation metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from deepshield.config import AudioModelConfig, VisualModelConfig  # noqa: E402
from deepshield.evaluation.metrics import compute_binary_classification_metrics  # noqa: E402
from deepshield.losses.classification import (  # noqa: E402
    BinaryClassificationLoss,
    compute_pos_weight_from_labels,
)
from deepshield.models.audio_encoder import (  # noqa: E402
    AudioLogMelCNN,
    Wav2Vec2AudioClassifier,
)
from deepshield.models.visual_encoder import FrameVisualClassifier  # noqa: E402
from deepshield.models.visual_temporal import (  # noqa: E402
    TemporalGRUClassifier,
    VisualTemporalModel,
)


class TestVisualAndAudioModels(unittest.TestCase):
    def test_visual_frame_cnn_and_temporal_gru_mask_invariance(self) -> None:
        frames_a = torch.rand(2, 5, 3, 64, 64)
        frames_b = frames_a.clone()
        # Corrupt padded tail frames where visual_mask is False
        frames_b[0, 3:] = 0.99
        frames_b[1, 4:] = 0.01
        mask = torch.tensor(
            [
                [True, True, True, False, False],
                [True, True, True, True, False],
            ],
            dtype=torch.bool,
        )

        for backbone in ("builtin_xception", "builtin_efficientnet"):
            for variant in ("frame_cnn", "cnn_gru"):
                cfg = VisualModelConfig(
                    variant=variant,
                    backbone=backbone,
                    pretrained=False,
                    embedding_dim=64,
                    gru_hidden_size=32,
                    gru_num_layers=1,
                )
                model = (
                    FrameVisualClassifier(cfg)
                    if variant == "frame_cnn"
                    else VisualTemporalModel(cfg)
                )
                model.eval()
                with torch.no_grad():
                    out_a = model(frames_a, visual_mask=mask)
                    out_b = model(frames_b, visual_mask=mask)

                self.assertEqual(out_a["logits"].shape, (2, 1))
                self.assertEqual(out_a["embeddings"].shape[0], 2)
                self.assertTrue(torch.allclose(out_a["logits"], out_b["logits"], atol=1e-5))
                self.assertTrue(
                    torch.allclose(out_a["embeddings"], out_b["embeddings"], atol=1e-5)
                )

    def test_temporal_gru_pooling_modes_and_gradients(self) -> None:
        emb = torch.randn(2, 6, 32, requires_grad=True)
        mask = torch.tensor(
            [
                [True, True, True, True, False, False],
                [True, True, True, False, False, False],
            ]
        )
        for mode in ("attention", "mean", "last"):
            cfg = VisualModelConfig(
                embedding_dim=32,
                gru_hidden_size=16,
                gru_num_layers=2,
                temporal_pooling=mode,
            )
            gru = TemporalGRUClassifier(cfg)
            out = gru(emb, visual_mask=mask)
            self.assertEqual(out["logits"].shape, (2, 1))
            self.assertEqual(out["attention_weights"].shape, (2, 6))
            out["logits"].sum().backward(retain_graph=True)

    def test_audio_log_mel_cnn_forward_and_backward(self) -> None:
        cfg = AudioModelConfig(
            variant="audio_cnn",
            n_mels=80,
            base_channels=16,
            embedding_dim=64,
        )
        model = AudioLogMelCNN(cfg)
        log_mel = torch.randn(2, 1, 80, 100)
        audio_mask = torch.ones((2, 100), dtype=torch.bool)
        audio_mask[1, 60:] = False

        out = model(log_mel, audio_mask=audio_mask)
        self.assertEqual(out["logits"].shape, (2, 1))
        self.assertEqual(out["embeddings"].shape, (2, 64))
        out["logits"].sum().backward()

    def test_wav2vec2_unpretrained_forward(self) -> None:
        cfg = AudioModelConfig(
            variant="wav2vec2",
            embedding_dim=64,
            wav2vec2_pretrained=False,
        )
        model = Wav2Vec2AudioClassifier(cfg)
        waveform = torch.randn(2, 8000)
        wf_mask = torch.ones((2, 8000), dtype=torch.bool)
        wf_mask[1, 5000:] = False
        out = model(waveform, waveform_mask=wf_mask)
        self.assertEqual(out["logits"].shape, (2, 1))
        self.assertEqual(out["embeddings"].shape, (2, 64))


class TestLossesAndMetrics(unittest.TestCase):
    def test_pos_weight_and_masked_bce_loss(self) -> None:
        pw = compute_pos_weight_from_labels([0, 0, 0, 1], max_weight=10.0)
        self.assertAlmostEqual(pw, 3.0)

        loss_fn = BinaryClassificationLoss(pos_weight=pw, label_smoothing=0.05)
        logits = torch.tensor([[1.5], [-1.0], [10.0]])
        targets = torch.tensor([1, 0, 1])
        mask = torch.tensor([True, True, False])
        loss = loss_fn(logits, targets, sample_mask=mask)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.item()), 0.0)

    def test_binary_metrics_and_single_class_guard(self) -> None:
        metrics = compute_binary_classification_metrics(
            y_true=[0, 0, 1, 1],
            y_prob=[0.1, 0.4, 0.7, 0.9],
            threshold=0.5,
        )
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["balanced_accuracy"], 1.0)
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["pr_auc"], 1.0)
        self.assertEqual(metrics["confusion_matrix"], [[2, 0], [0, 2]])

        single = compute_binary_classification_metrics(
            y_true=[1, 1, 1],
            y_prob=[0.2, 0.8, 0.9],
        )
        self.assertIsNone(single["roc_auc"])
        self.assertIsNone(single["pr_auc"])


if __name__ == "__main__":
    unittest.main()
