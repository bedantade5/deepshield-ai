"""Shared UI helpers, cached model loading, and report download widgets."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from deepshield.config import ProjectConfig, load_config
from deepshield.inference.aggregation import (
    EVIDENCE_DISCLAIMER,
    VideoAnalysisResult,
    VisualArtifactBundle,
)
from deepshield.inference.analyzer import DeepShieldAnalyzer, discover_checkpoints
from deepshield.inference.report import (
    build_analysis_report_html,
    build_analysis_report_json,
    build_analysis_report_markdown,
)


def inject_base_styles() -> None:
    st.markdown(
        """
        <style>
        .ds-badge {
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.85rem;
            font-variant-numeric: tabular-nums;
        }
        .ds-badge-real { background: #dcfce7; color: #166534; }
        .ds-badge-fake { background: #fee2e2; color: #991b1b; }
        .ds-badge-warn { background: #fef3c7; color: #92400e; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading trained DeepShield checkpoints...")
def load_analyzer_cached(
    fusion_ckpt: str | None,
    visual_ckpt: str | None,
    audio_ckpt: str | None,
    sync_ckpt: str | None,
) -> DeepShieldAnalyzer:
    cfg = load_config()
    if fusion_ckpt:
        return DeepShieldAnalyzer(project_config=cfg, fusion_checkpoint=fusion_ckpt)
    return DeepShieldAnalyzer(
        project_config=cfg,
        visual_checkpoint=visual_ckpt,
        audio_checkpoint=audio_ckpt,
        sync_checkpoint=sync_ckpt,
    )


def render_checkpoint_sidebar(cfg: ProjectConfig) -> dict[str, str | None]:
    """Sidebar controls for selecting trained checkpoints without retraining."""
    st.sidebar.markdown("### Model Checkpoints")
    discovered = discover_checkpoints(cfg.paths.checkpoints_dir)

    fusion_opts = [str(p) for p in discovered["fusion"]]
    if fusion_opts:
        default_idx = 0
        for idx, p in enumerate(fusion_opts):
            if "ragmf_full" in Path(p).name.lower():
                default_idx = idx
                break
        selected = st.sidebar.selectbox(
            "Fusion checkpoint",
            options=fusion_opts,
            index=default_idx,
            format_func=lambda p: Path(p).name,
        )
        return {
            "ready": "true",
            "fusion_ckpt": selected,
            "visual_ckpt": None,
            "audio_ckpt": None,
            "sync_ckpt": None,
        }

    vis_opts = [str(p) for p in discovered["visual"]]
    aud_opts = [str(p) for p in discovered["audio"]]
    sync_opts = ["None"] + [str(p) for p in discovered["sync"]]

    if vis_opts and aud_opts:
        vis_sel = st.sidebar.selectbox(
            "Visual checkpoint", options=vis_opts, format_func=lambda p: Path(p).name
        )
        aud_sel = st.sidebar.selectbox(
            "Audio checkpoint", options=aud_opts, format_func=lambda p: Path(p).name
        )
        sync_sel = st.sidebar.selectbox(
            "Sync checkpoint (optional)",
            options=sync_opts,
            format_func=lambda p: p if p == "None" else Path(p).name,
        )
        return {
            "ready": "true",
            "fusion_ckpt": None,
            "visual_ckpt": vis_sel,
            "audio_ckpt": aud_sel,
            "sync_ckpt": None if sync_sel == "None" else sync_sel,
        }

    custom_ckpt = st.sidebar.text_input(
        "Custom fusion checkpoint (.pt)",
        value="",
        placeholder="artifacts/checkpoints/fusion_ragmf_best.pt",
    )
    if custom_ckpt.strip() and Path(custom_ckpt.strip()).is_file():
        return {
            "ready": "true",
            "fusion_ckpt": custom_ckpt.strip(),
            "visual_ckpt": None,
            "audio_ckpt": None,
            "sync_ckpt": None,
        }

    st.sidebar.warning(
        "No trained checkpoints found in `artifacts/checkpoints/`. "
        "Train models with `scripts/train_fusion.py` or `scripts/run_experiments.py` first."
    )
    return {
        "ready": "false",
        "fusion_ckpt": None,
        "visual_ckpt": None,
        "audio_ckpt": None,
        "sync_ckpt": None,
    }


def render_evidence_notice() -> None:
    st.info(EVIDENCE_DISCLAIMER)


def render_report_downloads(
    result: VideoAnalysisResult,
    artifacts: VisualArtifactBundle | None,
) -> None:
    st.markdown("#### Download Analysis Report")
    stem = Path(result.video_metadata.filename).stem
    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button(
            label="Download HTML Report",
            data=build_analysis_report_html(result, artifacts),
            file_name=f"{stem}_deepshield_report.html",
            mime="text/html",
            use_container_width=True,
        )
    with col2:
        st.download_button(
            label="Download JSON Report",
            data=build_analysis_report_json(result),
            file_name=f"{stem}_deepshield_report.json",
            mime="application/json",
            use_container_width=True,
        )
    with col3:
        st.download_button(
            label="Download Markdown Report",
            data=build_analysis_report_markdown(result),
            file_name=f"{stem}_deepshield_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
