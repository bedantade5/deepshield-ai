"""Automated tests for the DeepShield AI FastAPI backend."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from deepshield.api.app import create_app  # noqa: E402
from tests.test_preprocessing import _write_synthetic_avi  # noqa: E402


class TestFastAPIBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app(project_root=_REPO_ROOT)
        cls.client = TestClient(cls.app)

    def test_health_and_workspaces_and_experiments(self) -> None:
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json(), {"status": "ok"})

        ws_resp = self.client.get("/api/workspaces")
        self.assertEqual(ws_resp.status_code, 200)
        ws_data = ws_resp.json()
        self.assertIn("has_expanded", ws_data)
        self.assertIn("workspaces", ws_data)
        self.assertIn("mp4", ws_data["supported_extensions"])
        self.assertTrue(len(ws_data["workspaces"]) >= 1)

        default_ws = ws_data["default_workspace"]
        exp_resp = self.client.get(f"/api/experiments?workspace={default_ws}")
        self.assertEqual(exp_resp.status_code, 200)
        exp_data = exp_resp.json()
        self.assertEqual(exp_data["workspace"], default_ws)
        self.assertIn("ablation_table", exp_data)
        self.assertIn("robustness_results", exp_data)
        self.assertIn("generalization", exp_data)
        self.assertIn("figures", exp_data)

        if exp_data["figures"]:
            fig_url = exp_data["figures"][0]["url"]
            fig_resp = self.client.get(fig_url)
            self.assertEqual(fig_resp.status_code, 200)
            self.assertEqual(fig_resp.headers["content-type"], "image/png")

        bad_fig = self.client.get("/api/figures/baseline/..%2Fsecret.png")
        self.assertIn(bad_fig.status_code, (400, 404))
        missing_fig = self.client.get("/api/figures/baseline/does_not_exist.png")
        self.assertEqual(missing_fig.status_code, 404)

    def test_upload_validation_errors(self) -> None:
        bad_ext = self.client.post(
            "/api/analyze",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(bad_ext.status_code, 400)

        empty_mp4 = self.client.post(
            "/api/analyze",
            files={"file": ("empty.mp4", b"", "video/mp4")},
        )
        self.assertEqual(empty_mp4.status_code, 400)

        missing_report = self.client.get("/api/reports/nonexistent-id?format=json")
        self.assertEqual(missing_report.status_code, 404)

    def test_analyze_video_and_download_reports(self) -> None:
        ws_data = self.client.get("/api/workspaces").json()
        ready_ws = next((w["id"] for w in ws_data["workspaces"] if w["ready"]), None)
        if ready_ws is None:
            self.skipTest("No trained checkpoints present in workspace artifacts.")

        with tempfile.TemporaryDirectory() as tmp:
            avi_path = Path(tmp) / "sample_clip.avi"
            _write_synthetic_avi(avi_path, fps=16.0, duration_sec=1.25)
            with avi_path.open("rb") as fh:
                resp = self.client.post(
                    "/api/analyze",
                    files={"file": ("sample_clip.avi", fh, "video/x-msvideo")},
                    data={
                        "workspace": ready_ws,
                        "compute_gradcam": "true",
                        "compute_windows": "true",
                    },
                )

        self.assertEqual(resp.status_code, 200, msg=resp.text)
        payload = resp.json()
        self.assertEqual(payload["workspace"], ready_ws)
        analysis_id = payload["analysis_id"]
        self.assertTrue(analysis_id)

        result = payload["result"]
        self.assertIn(
            result["predicted_class"],
            {
                "BONAFIDE",
                "SYNTHETIC_AUDIO_T2A",
                "SYNTHETIC_AUDIO_V2A",
                "SYNTHETIC_VIDEO_T2V",
                "SYNTHETIC_AV",
            },
        )
        self.assertEqual(len(result["class_probabilities"]), 5)
        self.assertIn("modality_weights", result)
        self.assertFalse(result["quality"]["audio_available"])
        self.assertGreater(len(payload["visuals"]["gradcam_frames"]), 0)
        self.assertGreater(len(result["exploratory_windows"]), 0)

        for fmt, ctype, ext in (
            ("html", "text/html", ".html"),
            ("json", "application/json", ".json"),
            ("markdown", "text/markdown", ".md"),
        ):
            dl = self.client.get(f"/api/reports/{analysis_id}?format={fmt}")
            self.assertEqual(dl.status_code, 200)
            self.assertIn(ctype, dl.headers["content-type"])
            self.assertIn(ext, dl.headers["content-disposition"])
            if fmt == "json":
                parsed = json.loads(dl.text)
                self.assertEqual(parsed["predicted_class"], result["predicted_class"])

    def test_missing_checkpoints_returns_503_and_hides_expanded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            isolated_app = create_app(project_root=Path(tmp))
            isolated_client = TestClient(isolated_app)

            ws_data = isolated_client.get("/api/workspaces").json()
            self.assertFalse(ws_data["has_expanded"])
            self.assertEqual(ws_data["default_workspace"], "baseline")
            self.assertEqual([w["id"] for w in ws_data["workspaces"]], ["baseline"])

            avi_path = Path(tmp) / "clip.avi"
            _write_synthetic_avi(avi_path, fps=8.0, duration_sec=1.0)
            with avi_path.open("rb") as fh:
                resp = isolated_client.post(
                    "/api/analyze",
                    files={"file": ("clip.avi", fh, "video/x-msvideo")},
                )
            self.assertEqual(resp.status_code, 503)


if __name__ == "__main__":
    unittest.main()
