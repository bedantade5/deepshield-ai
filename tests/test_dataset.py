"""Automated tests for VCapAV PyTorch Datasets, DataLoaders, batching, and preprocess CLI."""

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

from deepshield.cli import main as cli_main  # noqa: E402
from deepshield.config import (  # noqa: E402
    AudioPreprocessingConfig,
    PreprocessingConfig,
    SynchronizationConfig,
    VideoPreprocessingConfig,
)
from deepshield.data.dataset import (  # noqa: E402
    VCapAVMultimodalDataset,
    create_dataloader,
)
from deepshield.data.manifest import build_manifest, save_manifest  # noqa: E402
from deepshield.data.splitting import create_splits  # noqa: E402
from deepshield.preprocessing.cache import (  # noqa: E402
    resolve_cache_root,
    run_preprocessing_pipeline,
)
from tests.test_preprocessing import _write_synthetic_avi, _write_synthetic_wav  # noqa: E402


def _create_local_vcapav_media(root: Path) -> None:
    """Create 6 distinct source clips spanning VCapAV classes (1 intentionally silent)."""
    for idx in range(1, 7):
        sid = f"clip{idx:03d}_000010"
        if idx in (1, 2):
            vid = root / "BONAFIDE" / f"{sid}.avi"
            _write_synthetic_avi(vid, fps=12.0, duration_sec=1.5, width=128, height=128)
            _write_synthetic_wav(vid.with_suffix(".wav"), sample_rate=22050, duration_sec=1.5, channels=1)
        elif idx == 3:
            # AudioCraft T2A paired with real video
            vid = root / "VGGsound_video" / f"{sid}.avi"
            _write_synthetic_avi(vid, fps=12.0, duration_sec=1.5, width=128, height=128)
            _write_synthetic_wav(
                root / "SYNTHETIC_AUDIO_T2A" / "audiocraft" / f"{sid}.wav",
                sample_rate=16000,
                duration_sec=1.5,
                channels=1,
            )
        elif idx == 4:
            # V2A paired with real video
            vid = root / "VGGsound_video" / f"{sid}.avi"
            _write_synthetic_avi(vid, fps=12.0, duration_sec=1.5, width=128, height=128)
            _write_synthetic_wav(
                root / "SYNTHETIC_AUDIO_V2A" / "V2A_mapper" / f"{sid}.wav",
                sample_rate=16000,
                duration_sec=1.5,
                channels=1,
            )
        elif idx == 5:
            # Kling T2V silent clip (no real audio companion -> tests missing-audio resilience)
            vid = root / "T2V_Kling" / f"{sid}.avi"
            _write_synthetic_avi(vid, fps=12.0, duration_sec=1.5, width=128, height=128)
        else:
            # SYNTHETIC_AV
            vid = root / "SYNTHETIC_AV" / f"{sid}.avi"
            _write_synthetic_avi(vid, fps=12.0, duration_sec=1.5, width=128, height=128)
            _write_synthetic_wav(vid.with_suffix(".wav"), sample_rate=16000, duration_sec=1.5, channels=1)


class TestPyTorchDatasetAndPipeline(unittest.TestCase):
    def test_dataset_modalities_batching_and_split_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset_root = tmp_path / "VCapAV"
            _create_local_vcapav_media(dataset_root)

            samples, _ = build_manifest(dataset_root)
            self.assertEqual(len(samples), 6)
            split_samples, audit = create_splits(samples)
            self.assertTrue(audit.leakage_free)

            split_manifest = tmp_path / "splits.csv"
            save_manifest(split_samples, split_manifest)

            pre_cfg = PreprocessingConfig(
                video=VideoPreprocessingConfig(
                    target_fps=4.0,
                    max_frames_per_video=8,
                    frame_size=(112, 112),
                ),
                audio=AudioPreprocessingConfig(
                    sample_rate=16000,
                    max_duration_sec=2.0,
                    n_mels=64,
                    hop_length=256,
                ),
                synchronization=SynchronizationConfig(
                    window_sec=1.0,
                    stride_sec=0.5,
                    max_windows=4,
                ),
            )
            cache_root = resolve_cache_root(
                preprocessing_config=pre_cfg,
                processed_dir=tmp_path / "processed",
            )
            summary = run_preprocessing_pipeline(
                samples=split_samples,
                dataset_root=dataset_root,
                cache_root=cache_root,
                config=pre_cfg,
            )
            self.assertEqual(summary["processed_new"], 6)
            self.assertEqual(summary["missing_audio_samples"], 1)

            summary_cached = run_preprocessing_pipeline(
                samples=split_samples,
                dataset_root=dataset_root,
                cache_root=cache_root,
                config=pre_cfg,
            )
            self.assertEqual(summary_cached["reused_cached"], 6)
            self.assertEqual(summary_cached["processed_new"], 0)

            ds_train = VCapAVMultimodalDataset.from_manifest(
                split_manifest, cache_root, preprocessing_config=pre_cfg, split="train", modality="audiovisual"
            )
            ds_val = VCapAVMultimodalDataset.from_manifest(
                split_manifest, cache_root, preprocessing_config=pre_cfg, split="val", modality="audiovisual"
            )
            ds_test = VCapAVMultimodalDataset.from_manifest(
                split_manifest, cache_root, preprocessing_config=pre_cfg, split="test", modality="audiovisual"
            )
            train_ids = {s.sample_id for s in ds_train.samples}
            val_ids = {s.sample_id for s in ds_val.samples}
            test_ids = {s.sample_id for s in ds_test.samples}
            self.assertEqual(len(train_ids & val_ids), 0)
            self.assertEqual(len(train_ids & test_ids), 0)
            self.assertEqual(len(val_ids & test_ids), 0)
            self.assertEqual(len(train_ids) + len(val_ids) + len(test_ids), 6)

            loader = create_dataloader(ds_train, batch_size=2, shuffle=False, num_workers=0)
            batch = next(iter(loader))
            bs = len(batch["sample_id"])
            self.assertEqual(batch["scene_frames"].shape, (bs, 8, 3, 112, 112))
            self.assertEqual(batch["log_mel"].shape[:2], (bs, 1))
            self.assertEqual(batch["log_mel"].shape[2], 64)
            self.assertEqual(batch["window_timestamps_sec"].shape, (bs, 4, 2))
            self.assertEqual(batch["window_mel_bounds"].shape, (bs, 4, 2))
            self.assertEqual(batch["quality_vector"].shape, (bs, 8))
            self.assertEqual(batch["label"].dtype, torch.int64)
            self.assertTrue(bool(torch.all(batch["sample_valid"])))

            ds_vis = VCapAVMultimodalDataset(
                split_samples, cache_root, preprocessing_config=pre_cfg, modality="visual"
            )
            vis_item = ds_vis[0]
            self.assertIn("scene_frames", vis_item)
            self.assertNotIn("log_mel", vis_item)

            ds_aud = VCapAVMultimodalDataset(
                split_samples, cache_root, preprocessing_config=pre_cfg, modality="audio"
            )
            aud_item = ds_aud[0]
            self.assertIn("log_mel", aud_item)
            self.assertNotIn("scene_frames", aud_item)

            corrupt_path = cache_root / "samples" / f"{ds_train.samples[0].sample_id}.npz"
            corrupt_path.write_bytes(b"corrupt")
            ds_resilient = VCapAVMultimodalDataset(
                split_samples,
                cache_root,
                preprocessing_config=pre_cfg,
                split="train",
                skip_missing_cache=False,
                drop_invalid=False,
            )
            item_corrupt = ds_resilient[0]
            self.assertFalse(bool(item_corrupt["sample_valid"].item()))

    def test_preprocess_cli_subset_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset_root = tmp_path / "VCapAV"
            _create_local_vcapav_media(dataset_root)

            manifest_csv = tmp_path / "manifest.csv"
            splits_csv = tmp_path / "splits.csv"
            processed_dir = tmp_path / "processed"
            summary_json = tmp_path / "pre_summary.json"

            self.assertEqual(
                cli_main(
                    [
                        "build-manifest",
                        "--dataset-root",
                        str(dataset_root),
                        "--output",
                        str(manifest_csv),
                        "--summary-output",
                        str(tmp_path / "manifest_summary.json"),
                    ]
                ),
                0,
            )
            self.assertEqual(
                cli_main(
                    [
                        "create-splits",
                        "--manifest",
                        str(manifest_csv),
                        "--output",
                        str(splits_csv),
                        "--audit-output",
                        str(tmp_path / "split_audit.json"),
                    ]
                ),
                0,
            )
            self.assertEqual(
                cli_main(
                    [
                        "preprocess",
                        "--dataset-root",
                        str(dataset_root),
                        "--manifest",
                        str(splits_csv),
                        "--config",
                        str(_REPO_ROOT / "configs" / "preprocessing" / "subset_dev.yaml"),
                        "--output-dir",
                        str(processed_dir),
                        "--summary-output",
                        str(summary_json),
                        "--limit",
                        "2",
                    ]
                ),
                0,
            )
            self.assertTrue(summary_json.is_file())
            npz_files = list(processed_dir.rglob("*.npz"))
            self.assertEqual(len(npz_files), 2)


if __name__ == "__main__":
    unittest.main()
