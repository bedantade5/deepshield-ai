"""Unit tests for VCapAV remote Hugging Face access, ZIP range streaming, and LRU cache."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from huggingface_hub.utils import HfHubHTTPError

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from deepshield.config import RemoteVCapAVConfig  # noqa: E402
from deepshield.data.remote import BoundedLocalCache, VCapAVRemoteClient  # noqa: E402


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


class _SeekableBytesFS:
    """In-memory stand-in for `HfFileSystem` supporting binary range reads (`seek`/`read`)."""

    def __init__(self, archive_bytes: dict[str, bytes]) -> None:
        self.archive_bytes = archive_bytes
        self.open_calls: list[str] = []

    def open(self, uri: str, mode: str = "rb") -> io.BytesIO:
        self.open_calls.append(uri)
        for suffix, raw in self.archive_bytes.items():
            if uri.endswith(suffix):
                return io.BytesIO(raw)
        raise FileNotFoundError(f"Missing remote uri: {uri}")


class TestRemoteAccessAndBoundedCache(unittest.TestCase):
    def test_bounded_cache_lru_eviction_by_file_count_and_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = BoundedLocalCache(
                cache_dir=Path(tmp) / "cache",
                max_cache_gb=1e-6,  # ~1073 bytes ceiling
                max_cached_files=2,
            )
            p1 = cache.write_bytes_atomic(
                "arc.zip", "a.wav", lambda h: h.write(b"a" * 400), expected_size=400
            )
            os.utime(p1, (1000, 1000))
            p2 = cache.write_bytes_atomic(
                "arc.zip", "b.wav", lambda h: h.write(b"b" * 400), expected_size=400
            )
            os.utime(p2, (2000, 2000))
            p3 = cache.write_bytes_atomic(
                "arc.zip", "c.wav", lambda h: h.write(b"c" * 400), expected_size=400
            )

            stats = cache.stats()
            self.assertLessEqual(stats["cached_files"], 2)
            self.assertFalse(p1.exists())
            self.assertTrue(p2.exists())
            self.assertTrue(p3.exists())

    def test_remote_stream_lists_central_directory_and_extracts_member(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            zip_raw = _make_zip_bytes(
                {
                    "clip_001.mp4": b"mp4-payload-one",
                    "nested/clip_002.mp4": b"mp4-payload-two",
                }
            )
            fs = _SeekableBytesFS({"VGGsound_test_14923_video_cut.zip": zip_raw})
            cfg = RemoteVCapAVConfig(
                repo_id="WailyWang/VCapAV",
                access_mode="remote_stream",
                cache_dir=Path(tmp) / "vcapav_cache",
                retry_backoff_sec=0.01,
            )
            client = VCapAVRemoteClient(config=cfg, api=MagicMock(), fs=fs)

            members = client.list_archive_members("VGGsound_test_14923_video_cut.zip")
            self.assertEqual(len(members), 2)
            self.assertTrue(client.cache.index_path("VGGsound_test_14923_video_cut.zip").is_file())

            # Second call reads local JSON index without calling remote fs.open again
            calls_before = len(fs.open_calls)
            members_cached = client.list_archive_members("VGGsound_test_14923_video_cut.zip")
            self.assertEqual(len(members_cached), 2)
            self.assertEqual(len(fs.open_calls), calls_before)

            local_member = client.fetch_member(
                "VGGsound_test_14923_video_cut.zip", "nested/clip_002.mp4"
            )
            self.assertTrue(local_member.is_file())
            self.assertEqual(local_member.read_bytes(), b"mp4-payload-two")

            # Missing member raises FileNotFoundError
            with self.assertRaises(FileNotFoundError):
                client.fetch_member("VGGsound_test_14923_video_cut.zip", "does_not_exist.mp4")

    def test_auto_mode_retries_and_falls_back_to_selective_download(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fallback_zip = tmp_path / "downloaded_archive.zip"
            fallback_zip.write_bytes(_make_zip_bytes({"audio_x.wav": b"wav-fallback-bytes"}))

            bad_fs = MagicMock()
            bad_fs.open.side_effect = OSError("simulated byte-range disruption")

            cfg = RemoteVCapAVConfig(
                repo_id="WailyWang/VCapAV",
                access_mode="auto",
                cache_dir=tmp_path / "vcapav_cache",
                max_retries=2,
                retry_backoff_sec=0.01,
            )
            client = VCapAVRemoteClient(config=cfg, api=MagicMock(), fs=bad_fs)

            with patch(
                "deepshield.data.remote.hf_hub_download",
                return_value=str(fallback_zip),
            ) as mock_dl:
                out_path = client.fetch_member("T2A/audioLDM1_audio_cut.zip", "audio_x.wav")
                self.assertEqual(out_path.read_bytes(), b"wav-fallback-bytes")
                self.assertTrue(mock_dl.called)

    def test_auth_and_404_errors_surface_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = RemoteVCapAVConfig(
                access_mode="remote_stream",
                cache_dir=Path(tmp) / "cache",
                max_retries=2,
                retry_backoff_sec=0.01,
            )

            resp_401 = MagicMock()
            resp_401.status_code = 401
            api_auth_fail = MagicMock()
            api_auth_fail.dataset_info.side_effect = HfHubHTTPError("unauthorized", response=resp_401)
            client_auth = VCapAVRemoteClient(config=cfg, api=api_auth_fail, fs=MagicMock())
            with self.assertRaises(PermissionError):
                client_auth.list_repo_files()

            resp_404 = MagicMock()
            resp_404.status_code = 404
            api_not_found = MagicMock()
            api_not_found.dataset_info.side_effect = HfHubHTTPError("missing", response=resp_404)
            client_404 = VCapAVRemoteClient(config=cfg, api=api_not_found, fs=MagicMock())
            with self.assertRaises(FileNotFoundError):
                client_404.list_repo_files()


if __name__ == "__main__":
    unittest.main()
