"""Lightweight FastAPI backend connecting DeepShield AI inference & experiments to Next.js."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import tempfile
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from PIL import Image

from deepshield.config import ProjectConfig, load_config
from deepshield.inference.aggregation import VideoAnalysisResult, VisualArtifactBundle
from deepshield.inference.analyzer import DeepShieldAnalyzer, discover_checkpoints
from deepshield.inference.report import (
    build_analysis_report_html,
    build_analysis_report_json,
    build_analysis_report_markdown,
)
from deepshield.inference.video_pipeline import VideoValidationError
from deepshield.utils.logger import get_logger

logger = get_logger(__name__)

WorkspaceId = Literal["expanded", "baseline"]
_SAFE_PNG_RE = re.compile(r"^[A-Za-z0-9_.-]+\.png$")


def _rgb_to_data_uri(rgb: np.ndarray) -> str:
    img = Image.fromarray(rgb.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _clean_record(record: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for k, v in record.items():
        if pd.isna(v):
            cleaned[k] = None
        elif isinstance(v, (np.floating, float)):
            cleaned[k] = round(float(v), 6)
        elif isinstance(v, (np.integer, int)):
            cleaned[k] = int(v)
        else:
            cleaned[k] = v
    return cleaned


def _parse_weights_cell(raw: Any) -> list[float] | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    if isinstance(raw, list):
        return [float(x) for x in raw]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [float(x) for x in parsed]
        except json.JSONDecodeError:
            return None
    return None


class _BackendState:
    """Thread-safe analyzer cache and bounded recent analysis store."""

    def __init__(self, project_root: Path | None = None, max_analyses: int = 16) -> None:
        self.base_cfg = load_config(project_root=project_root)
        self.project_root = self.base_cfg.paths.project_root
        self._lock = threading.RLock()
        self._analyzers: dict[str, DeepShieldAnalyzer] = {}
        self._analyses: OrderedDict[str, tuple[VideoAnalysisResult, VisualArtifactBundle]] = (
            OrderedDict()
        )
        self._max_analyses = max_analyses

    def has_expanded(self) -> bool:
        return (self.project_root / "artifacts" / "expanded").is_dir()

    def resolve_workspace_config(self, workspace: str | None = None) -> tuple[WorkspaceId, ProjectConfig]:
        has_exp = self.has_expanded()
        ws: WorkspaceId = "expanded" if (workspace == "expanded" and has_exp) else (
            "baseline" if workspace == "baseline" else ("expanded" if has_exp else "baseline")
        )
        preproc_path: Path | None = None
        if ws == "expanded":
            candidate = self.project_root / "configs" / "preprocessing" / "expanded_dev.yaml"
            if candidate.is_file():
                preproc_path = candidate
        else:
            candidate = self.project_root / "configs" / "preprocessing" / "subset_dev.yaml"
            if candidate.is_file():
                preproc_path = candidate

        cfg = load_config(
            project_root=self.project_root,
            preprocessing_config_path=preproc_path,
        )
        if ws == "expanded":
            ws_root = self.project_root / "artifacts" / "expanded"
            cfg.paths = cfg.paths.model_copy(
                update={
                    "artifacts_dir": ws_root,
                    "checkpoints_dir": ws_root / "checkpoints",
                    "logs_dir": ws_root / "logs",
                    "predictions_dir": ws_root / "predictions",
                    "figures_dir": ws_root / "figures",
                    "reports_dir": ws_root / "reports",
                }
            )
        return ws, cfg

    def resolve_checkpoint_selection(self, cfg: ProjectConfig) -> dict[str, Any]:
        """Mirror Streamlit checkpoint discovery automatically (prefer ragmf_full)."""
        discovered = discover_checkpoints(cfg.paths.checkpoints_dir)
        fusion_opts = discovered["fusion"]
        if fusion_opts:
            preferred = sorted(
                fusion_opts,
                key=lambda p: (
                    0 if "ragmf_full" in p.name.lower() else 1 if "ragmf" in p.name.lower() else 2,
                    p.name,
                ),
            )[0]
            return {
                "ready": True,
                "mode": "fusion_checkpoint",
                "fusion_checkpoint": str(preferred),
                "fusion_name": preferred.name,
                "visual_checkpoint": None,
                "audio_checkpoint": None,
                "sync_checkpoint": None,
                "available_counts": {k: len(v) for k, v in discovered.items()},
            }

        vis_opts = discovered["visual"]
        aud_opts = discovered["audio"]
        sync_opts = discovered["sync"]
        if vis_opts and aud_opts:
            return {
                "ready": True,
                "mode": "independent_branches_late_fusion",
                "fusion_checkpoint": None,
                "fusion_name": f"{vis_opts[0].name} + {aud_opts[0].name}",
                "visual_checkpoint": str(vis_opts[0]),
                "audio_checkpoint": str(aud_opts[0]),
                "sync_checkpoint": str(sync_opts[0]) if sync_opts else None,
                "available_counts": {k: len(v) for k, v in discovered.items()},
            }

        return {
            "ready": False,
            "mode": "none",
            "fusion_checkpoint": None,
            "fusion_name": None,
            "visual_checkpoint": None,
            "audio_checkpoint": None,
            "sync_checkpoint": None,
            "available_counts": {k: len(v) for k, v in discovered.items()},
        }

    def get_analyzer(self, workspace: str | None = None) -> tuple[WorkspaceId, ProjectConfig, DeepShieldAnalyzer]:
        ws, cfg = self.resolve_workspace_config(workspace)
        sel = self.resolve_checkpoint_selection(cfg)
        if not sel["ready"]:
            raise FileNotFoundError(
                f"No trained checkpoints found in {cfg.paths.checkpoints_dir}. "
                "Train models first with `scripts/train_fusion.py` or `scripts/run_experiments.py`."
            )
        cache_key = json.dumps(
            {
                "ws": ws,
                "fusion": sel["fusion_checkpoint"],
                "visual": sel["visual_checkpoint"],
                "audio": sel["audio_checkpoint"],
                "sync": sel["sync_checkpoint"],
            },
            sort_keys=True,
        )
        with self._lock:
            analyzer = self._analyzers.get(cache_key)
            if analyzer is None:
                if sel["fusion_checkpoint"]:
                    analyzer = DeepShieldAnalyzer(
                        project_config=cfg,
                        fusion_checkpoint=sel["fusion_checkpoint"],
                    )
                else:
                    analyzer = DeepShieldAnalyzer(
                        project_config=cfg,
                        visual_checkpoint=sel["visual_checkpoint"],
                        audio_checkpoint=sel["audio_checkpoint"],
                        sync_checkpoint=sel["sync_checkpoint"],
                    )
                self._analyzers[cache_key] = analyzer
        return ws, cfg, analyzer

    def store_analysis(
        self, result: VideoAnalysisResult, artifacts: VisualArtifactBundle
    ) -> str:
        analysis_id = uuid.uuid4().hex
        with self._lock:
            self._analyses[analysis_id] = (result, artifacts)
            self._analyses.move_to_end(analysis_id)
            while len(self._analyses) > self._max_analyses:
                self._analyses.popitem(last=False)
        return analysis_id

    def get_analysis(
        self, analysis_id: str
    ) -> tuple[VideoAnalysisResult, VisualArtifactBundle] | None:
        with self._lock:
            return self._analyses.get(analysis_id)


def _serialize_artifacts(
    result: VideoAnalysisResult,
    artifacts: VisualArtifactBundle,
) -> dict[str, Any]:
    gradcam_frames: list[dict[str, Any]] = []
    if (
        artifacts.gradcam_overlays_rgb is not None
        and len(artifacts.gradcam_frame_indices) > 0
    ):
        for f_idx, overlay in zip(
            artifacts.gradcam_frame_indices, artifacts.gradcam_overlays_rgb
        ):
            ts = (
                float(artifacts.video_timestamps_sec[f_idx])
                if f_idx < len(artifacts.video_timestamps_sec)
                else 0.0
            )
            gradcam_frames.append(
                {
                    "frame_index": int(f_idx),
                    "timestamp_sec": round(ts, 3),
                    "image_data_uri": _rgb_to_data_uri(overlay),
                }
            )

    spectrogram_uri = (
        _rgb_to_data_uri(artifacts.spectrogram_rgb)
        if artifacts.spectrogram_rgb is not None
        else None
    )

    # Encode sampled scene frames referenced by exploratory windows (deduplicated by frame index)
    window_scene_frames: dict[str, str] = {}
    needed_indices = {
        int(w.representative_frame_idx)
        for w in result.exploratory_windows
        if w.representative_frame_idx is not None
    }
    for rep_idx in sorted(needed_indices):
        if 0 <= rep_idx < len(artifacts.scene_crops):
            window_scene_frames[str(rep_idx)] = _rgb_to_data_uri(
                artifacts.scene_crops[rep_idx]
            )

    return {
        "gradcam_layer_name": artifacts.gradcam_layer_name,
        "gradcam_frames": gradcam_frames,
        "spectrogram_data_uri": spectrogram_uri,
        "window_scene_frames": window_scene_frames,
    }


def create_app(project_root: Path | None = None) -> FastAPI:
    """Create and configure the DeepShield AI FastAPI application."""
    state = _BackendState(project_root=project_root)

    application = FastAPI(
        title="DeepShield AI API",
        description="A Multimodal Deepfake Detection System for AI-Generated Environmental Audio and Video.",
        version="0.1.0",
    )

    cors_raw = os.environ.get(
        "DEEPSHIELD_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    )
    allow_origins = [o.strip() for o in cors_raw.split(",") if o.strip()]
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/api/workspaces")
    def list_workspaces() -> dict[str, Any]:
        has_exp = state.has_expanded()
        items: list[dict[str, Any]] = []
        ids: list[WorkspaceId] = ["expanded", "baseline"] if has_exp else ["baseline"]
        for ws_id in ids:
            _, cfg = state.resolve_workspace_config(ws_id)
            ckpt_sel = state.resolve_checkpoint_selection(cfg)
            label = "Expanded" if ws_id == "expanded" else "Baseline"
            subtitle = (
                "242-source VCapAV (artifacts/expanded)"
                if ws_id == "expanded"
                else "132-sample subset (artifacts)"
            )
            items.append(
                {
                    "id": ws_id,
                    "label": label,
                    "subtitle": subtitle,
                    "ready": ckpt_sel["ready"],
                    "checkpoint_mode": ckpt_sel["mode"],
                    "active_checkpoint": ckpt_sel["fusion_name"],
                    "available_checkpoints": ckpt_sel["available_counts"],
                }
            )
        return {
            "has_expanded": has_exp,
            "default_workspace": "expanded" if has_exp else "baseline",
            "supported_extensions": [
                ext.lstrip(".") for ext in state.base_cfg.data.video_extensions
            ],
            "workspaces": items,
        }

    @application.post("/api/analyze")
    async def analyze_video(
        file: UploadFile = File(...),
        workspace: str | None = Form(default=None),
        compute_gradcam: bool = Form(default=True),
        compute_windows: bool = Form(default=True),
    ) -> dict[str, Any]:
        filename = Path(file.filename or "upload.mp4").name
        suffix = Path(filename).suffix.lower() or ".mp4"
        allowed = set(state.base_cfg.data.video_extensions)
        if suffix not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported video format {suffix!r}. Allowed: {sorted(allowed)}",
            )

        try:
            ws, _, analyzer = state.get_analyzer(workspace)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        tmp_dir = Path(tempfile.mkdtemp(prefix="deepshield_api_upload_"))
        tmp_path = tmp_dir / f"{Path(filename).stem}{suffix}"
        try:
            total_bytes = 0
            with tmp_path.open("wb") as dst:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    dst.write(chunk)
            if total_bytes == 0:
                raise HTTPException(status_code=400, detail="Uploaded video file is empty (0 bytes).")

            result, artifacts = analyzer.analyze(
                tmp_path,
                compute_gradcam=compute_gradcam,
                compute_windows=compute_windows,
            )
        except VideoValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Inference failed for %s", filename)
            raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        analysis_id = state.store_analysis(result, artifacts)
        return {
            "analysis_id": analysis_id,
            "workspace": ws,
            "result": result.model_dump(mode="json"),
            "visuals": _serialize_artifacts(result, artifacts),
        }

    @application.get("/api/reports/{analysis_id}")
    def download_report(
        analysis_id: str,
        format: Literal["html", "json", "markdown"] = Query(default="html"),
    ) -> Response:
        stored = state.get_analysis(analysis_id)
        if stored is None:
            raise HTTPException(
                status_code=404,
                detail="Analysis session not found or expired. Please re-run analysis.",
            )
        result, artifacts = stored
        stem = Path(result.video_metadata.filename).stem
        if format == "json":
            content = build_analysis_report_json(result)
            return Response(
                content=content,
                media_type="application/json",
                headers={
                    "Content-Disposition": f'attachment; filename="{stem}_deepshield_report.json"'
                },
            )
        if format == "markdown":
            content = build_analysis_report_markdown(result)
            return Response(
                content=content,
                media_type="text/markdown; charset=utf-8",
                headers={
                    "Content-Disposition": f'attachment; filename="{stem}_deepshield_report.md"'
                },
            )
        content = build_analysis_report_html(result, artifacts)
        return Response(
            content=content,
            media_type="text/html; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{stem}_deepshield_report.html"'
            },
        )

    @application.get("/api/experiments")
    def get_experiments(
        workspace: str | None = Query(default=None),
    ) -> dict[str, Any]:
        ws, cfg = state.resolve_workspace_config(workspace)
        reports_dir = cfg.paths.reports_dir
        figures_dir = cfg.paths.figures_dir
        ckpt_sel = state.resolve_checkpoint_selection(cfg)

        ablation_rows: list[dict[str, Any]] = []
        ablation_csv = reports_dir / "ablation_table.csv"
        if ablation_csv.is_file():
            df_ab = pd.read_csv(ablation_csv)
            for raw_row in df_ab.to_dict(orient="records"):
                row = _clean_record(raw_row)
                row["mean_modality_weights"] = _parse_weights_cell(row.get("mean_modality_weights"))
                ablation_rows.append(row)

        robustness_rows: list[dict[str, Any]] = []
        robustness_json = reports_dir / "robustness_results.json"
        if robustness_json.is_file():
            rob_payload = json.loads(robustness_json.read_text(encoding="utf-8"))
            robustness_rows = [_clean_record(r) for r in rob_payload.get("results", [])]

        generalization: dict[str, Any] | None = None
        gen_json = reports_dir / "generalization_report.json"
        if gen_json.is_file():
            generalization = json.loads(gen_json.read_text(encoding="utf-8"))

        visual_comparison: list[dict[str, Any]] = []
        vis_json = reports_dir / "visual_comparison.json"
        if vis_json.is_file():
            vis_payload = json.loads(vis_json.read_text(encoding="utf-8"))
            visual_comparison = [_clean_record(r) for r in vis_payload.get("comparison", [])]

        figures: list[dict[str, Any]] = []
        if figures_dir.is_dir():
            for fig_path in sorted(figures_dir.glob("*.png")):
                if _SAFE_PNG_RE.match(fig_path.name):
                    title = (
                        fig_path.stem.replace("_", " ")
                        .replace("ragmf", "RAGMF")
                        .replace("roc", "ROC")
                        .replace("pr", "PR")
                        .title()
                    )
                    figures.append(
                        {
                            "filename": fig_path.name,
                            "title": title,
                            "url": f"/api/figures/{ws}/{fig_path.name}",
                        }
                    )

        return {
            "workspace": ws,
            "checkpoint": ckpt_sel,
            "ablation_table": ablation_rows,
            "visual_comparison": visual_comparison,
            "robustness_results": robustness_rows,
            "generalization": generalization,
            "figures": figures,
        }

    @application.get("/api/figures/{workspace}/{filename}")
    def get_figure(workspace: WorkspaceId, filename: str) -> FileResponse:
        if workspace == "expanded" and not state.has_expanded():
            raise HTTPException(status_code=404, detail="Expanded workspace not found.")
        if not _SAFE_PNG_RE.match(filename):
            raise HTTPException(status_code=400, detail="Invalid figure filename.")
        _, cfg = state.resolve_workspace_config(workspace)
        target = (cfg.paths.figures_dir / filename).resolve()
        if not target.is_file() or target.parent != cfg.paths.figures_dir.resolve():
            raise HTTPException(status_code=404, detail="Figure not found.")
        return FileResponse(path=target, media_type="image/png")

    return application


app = create_app()
