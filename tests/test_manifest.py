"""Unit tests for config loading, schemas, VCapAV manifests, splitting, verify, and CLI."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from deepshield.cli import main as cli_main  # noqa: E402
from deepshield.config import SplittingConfig, load_config  # noqa: E402
from deepshield.data.labels import VCapAVCategory  # noqa: E402
from deepshield.data.manifest import (  # noqa: E402
    build_manifest,
    inspect_dataset_structure,
    load_manifest,
    save_manifest,
)
from deepshield.data.remote import RemoteZipMember, VCapAVRemoteClient  # noqa: E402
from deepshield.data.schema import (  # noqa: E402
    DatasetSample,
    GroupIdSource,
    SplitName,
    StorageMode,
)
from deepshield.data.splitting import create_splits, validate_splits  # noqa: E402
from deepshield.data.verify import verify_dataset_directory, verify_manifest  # noqa: E402
from tests.test_remote import _make_zip_bytes  # noqa: E402


def _write_dummy_file(path: Path, content: bytes = b"dummy-media") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _create_mock_local_vcapav(root: Path) -> None:
    """Create a synthetic local VCapAV tree spanning all 5 VCapAV categories."""
    # Real reference videos (uncategorized folder provides visual stream for T2A/V2A)
    for idx in range(1, 11):
        sid = f"src_{idx:03d}_000010"
        if idx <= 2:
            # BONAFIDE
            _write_dummy_file(root / "BONAFIDE" / f"{sid}.mp4")
            _write_dummy_file(root / "BONAFIDE" / f"{sid}.wav")
        elif idx <= 4:
            # SYNTHETIC_AUDIO_T2A
            _write_dummy_file(root / "VGGsound_video" / f"{sid}.mp4")
            _write_dummy_file(root / "SYNTHETIC_AUDIO_T2A" / "audiocraft" / f"{sid}.wav")
        elif idx <= 6:
            # SYNTHETIC_AUDIO_V2A
            _write_dummy_file(root / "VGGsound_video" / f"{sid}.mp4")
            _write_dummy_file(root / "SYNTHETIC_AUDIO_V2A" / "V2A_mapper" / f"{sid}.wav")
        elif idx <= 8:
            # SYNTHETIC_VIDEO_T2V
            _write_dummy_file(root / "T2V_Kling" / f"{sid}.mp4")
            _write_dummy_file(root / "BONAFIDE" / f"{sid}.wav")
        else:
            # SYNTHETIC_AV
            _write_dummy_file(root / "SYNTHETIC_AV" / f"{sid}.mp4")
            _write_dummy_file(root / "SYNTHETIC_AV" / f"{sid}_0.wav")


def _build_mock_remote_client(tmp_cache: Path) -> VCapAVRemoteClient:
    """Create a mocked VCapAVRemoteClient matching VCapAV's 9-archive structure."""
    real_v = _make_zip_bytes({f"s{i:02d}_000010.mp4": b"vid" for i in range(1, 7)})
    real_a = _make_zip_bytes({f"s{i:02d}_000010.wav": b"aud" for i in range(1, 7)})
    t2a_1 = _make_zip_bytes({f"s{i:02d}_000010.wav": b"t2a1" for i in range(1, 5)})
    v2a_m = _make_zip_bytes({f"s{i:02d}_000010.wav": b"v2a" for i in range(1, 5)})
    kling_v = _make_zip_bytes({f"s{i:02d}_000010.mp4": b"kling" for i in range(5, 7)})
    kling_a = _make_zip_bytes({f"s{i:02d}_000010_0.wav": b"kaud" for i in range(5, 7)})

    archive_map = {
        "VGGsound_test_14923_video_cut.zip": real_v,
        "VGGsound_test_14923_audio_cut.zip": real_a,
        "T2A/audioLDM1_audio_cut.zip": t2a_1,
        "V2A/V2A_mapper_audio_cut.zip": v2a_m,
        "T2V/T2V_Kling.zip": kling_v,
        "V2A/V2A_MLP_Kling.zip": kling_a,
    }
    siblings = [SimpleNamespace(rfilename=k, size=len(v)) for k, v in archive_map.items()]
    api = MagicMock()
    api.dataset_info.return_value = SimpleNamespace(siblings=siblings)

    fs = MagicMock()

    def _open(uri: str, mode: str = "rb"):
        import io

        for k, raw in archive_map.items():
            if uri.endswith(k):
                return io.BytesIO(raw)
        raise FileNotFoundError(uri)

    fs.open.side_effect = _open
    cfg = load_config(project_root=_REPO_ROOT).data.remote.model_copy(
        update={"cache_dir": tmp_cache}
    )
    return VCapAVRemoteClient(config=cfg, api=api, fs=fs)


class TestConfigSchemaAndVCapAVManifest(unittest.TestCase):
    def test_load_config_vcapav_defaults_and_env_precedence(self) -> None:
        cfg_default = load_config(project_root=_REPO_ROOT)
        self.assertEqual(cfg_default.data.dataset_name, "VCapAV")
        self.assertEqual(cfg_default.data.remote.repo_id, "WailyWang/VCapAV")
        self.assertEqual(cfg_default.fusion_model.num_classes, 5)
        self.assertEqual(cfg_default.preprocessing.audio.sample_rate, 16000)
        self.assertEqual(cfg_default.preprocessing.video.frame_size, (224, 224))

        with patch.dict(os.environ, {"DEEPSHIELD_DATASET_ROOT": "/env/vcapav"}, clear=False):
            cfg_env = load_config(project_root=_REPO_ROOT)
            self.assertEqual(cfg_env.data.dataset_root, Path("/env/vcapav"))
            cfg_arg = load_config(project_root=_REPO_ROOT, dataset_root="/arg/override")
            self.assertEqual(cfg_arg.data.dataset_root, Path("/arg/override"))

    def test_splitting_config_validates_sum(self) -> None:
        with self.assertRaises(ValueError):
            SplittingConfig(train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)

    def test_dataset_sample_rejects_inconsistent_label_flags(self) -> None:
        with self.assertRaises(ValueError):
            DatasetSample(
                sample_id="vcap_001",
                relative_path="VGGsound/a.mp4",
                label=VCapAVCategory.BONAFIDE,
                label_id=1,  # invalid for BONAFIDE
                video_is_synthetic=False,
                audio_is_synthetic=False,
                is_synthetic=False,
                authenticity="bonafide",
                source_category="VGGsound",
                label_source="remote_hf_archive",
                group_id="vsrc:a",
                group_id_source=GroupIdSource.VIDEO_SOURCE_ID,
            )

    def test_remote_inspection_manifest_splitting_and_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = load_config(project_root=_REPO_ROOT)
            # Restrict remote archive map in config to the 6 populated in mock client
            subset_archives = {
                k: v
                for k, v in cfg.data.remote.archives.items()
                if k in {"real_video", "real_audio", "t2a_audioldm1", "v2a_mapper", "t2v_kling", "v2a_mlp_kling"}
            }
            data_cfg = cfg.data.model_copy(
                update={
                    "dataset_root": None,
                    "remote": cfg.data.remote.model_copy(update={"archives": subset_archives}),
                }
            )
            client = _build_mock_remote_client(tmp_path / "cache")

            inspection = inspect_dataset_structure(
                dataset_root=None, data_config=data_cfg, remote_client=client
            )
            self.assertTrue(inspection.exists)
            self.assertEqual(inspection.inspection_mode, "remote_hf")
            self.assertTrue(inspection.remote_range_access_verified)
            self.assertEqual(inspection.unique_source_ids, 6)

            manifest_out = tmp_path / "vcapav_manifest.csv"
            samples, summary = build_manifest(
                dataset_root=None,
                data_config=data_cfg,
                manifest_path=manifest_out,
                remote_client=client,
                max_source_ids=6,
            )
            self.assertGreater(summary.included_samples, 0)
            self.assertEqual(set(summary.class_counts.keys()), {
                "BONAFIDE",
                "SYNTHETIC_AUDIO_T2A",
                "SYNTHETIC_AUDIO_V2A",
                "SYNTHETIC_VIDEO_T2V",
                "SYNTHETIC_AV",
            })
            self.assertTrue(all(s.storage_mode == StorageMode.REMOTE_HF_ZIP for s in samples))

            # Roundtrip CSV & JSONL
            self.assertEqual(len(load_manifest(manifest_out)), len(samples))
            jsonl_out = tmp_path / "vcapav_manifest.jsonl"
            save_manifest(samples, jsonl_out)
            self.assertEqual(len(load_manifest(jsonl_out)), len(samples))

            # Source-grouped leakage-safe splitting
            split_samples, audit = create_splits(samples, config=data_cfg.splitting)
            self.assertTrue(audit.leakage_free)
            self.assertEqual(audit.overlapping_groups_count, 0)
            self.assertEqual(audit.overlapping_source_ids_count, 0)

            split_csv = tmp_path / "splits.csv"
            save_manifest(split_samples, split_csv)
            rep = verify_manifest(
                split_csv,
                data_config=data_cfg,
                remote_client=client,
                check_remote_index=True,
            )
            self.assertTrue(rep.valid)
            self.assertFalse(rep.split_leakage_detected)

    def test_local_vcapav_cli_end_to_end_and_leakage_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = tmp_path / "VCapAV"
            _create_mock_local_vcapav(root)

            inspect_json = tmp_path / "reports" / "inspect.json"
            manifest_csv = tmp_path / "manifests" / "manifest.csv"
            summary_json = tmp_path / "reports" / "summary.json"
            splits_csv = tmp_path / "manifests" / "splits.csv"
            audit_json = tmp_path / "reports" / "audit.json"
            verify_json = tmp_path / "reports" / "verify.json"

            self.assertEqual(
                cli_main(["inspect", "--dataset-root", str(root), "--output", str(inspect_json)]),
                0,
            )
            self.assertEqual(
                cli_main(
                    [
                        "build-manifest",
                        "--dataset-root",
                        str(root),
                        "--output",
                        str(manifest_csv),
                        "--summary-output",
                        str(summary_json),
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
                        str(audit_json),
                    ]
                ),
                0,
            )
            self.assertEqual(
                cli_main(
                    [
                        "verify",
                        "--manifest",
                        str(splits_csv),
                        "--dataset-root",
                        str(root),
                        "--output",
                        str(verify_json),
                    ]
                ),
                0,
            )

            # Force source-ID leakage and check validate_splits + verify_manifest
            split_samples = load_manifest(splits_csv)
            # Duplicate same source_id in opposite split
            leaked = list(split_samples)
            first = leaked[0]
            other = SplitName.TEST if first.split != SplitName.TEST else SplitName.TRAIN
            leaked.append(first.model_copy(update={"sample_id": "dup_leak", "split": other}))
            self.assertFalse(validate_splits(leaked).leakage_free)


if __name__ == "__main__":
    unittest.main()
