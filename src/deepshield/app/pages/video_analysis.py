"""Page 1: Video Upload and Multimodal Synthetic Media Analysis."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from deepshield.app.components.ui import (
    load_analyzer_cached,
    render_evidence_notice,
    render_report_downloads,
)
from deepshield.config import ProjectConfig
from deepshield.inference.video_pipeline import VideoValidationError


def render_video_analysis_page(
    cfg: ProjectConfig,
    ckpt_selection: dict[str, str | None],
) -> None:
    st.title("DeepShield AI — Video Analysis")
    st.caption(
        "A Multimodal Deepfake Detection System for AI-Generated Environmental Audio and Video — "
        "upload a video clip to inspect visual scene dynamics, environmental audio, "
        "audio-visual correspondence, and five-category VCapAV evidence."
    )
    render_evidence_notice()

    allowed_exts = [ext.lstrip(".") for ext in cfg.data.video_extensions]
    uploaded = st.file_uploader(
        "Upload a video file",
        type=allowed_exts,
        accept_multiple_files=False,
    )

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        prev_name = st.session_state.get("uploaded_filename")
        prev_size = st.session_state.get("uploaded_size")
        if prev_name != uploaded.name or prev_size != len(raw_bytes):
            suffix = Path(uploaded.name).suffix or ".mp4"
            tmp_dir = Path(tempfile.mkdtemp(prefix="deepshield_upload_"))
            tmp_file = tmp_dir / f"{Path(uploaded.name).stem}{suffix}"
            tmp_file.write_bytes(raw_bytes)
            st.session_state["uploaded_video_path"] = str(tmp_file)
            st.session_state["uploaded_filename"] = uploaded.name
            st.session_state["uploaded_size"] = len(raw_bytes)
            st.session_state.pop("analysis_result", None)
            st.session_state.pop("analysis_artifacts", None)

    video_path_str = st.session_state.get("uploaded_video_path")
    if video_path_str and Path(video_path_str).is_file():
        col_vid, col_ctrl = st.columns([1.3, 1.0])
        with col_vid:
            st.video(video_path_str)
        with col_ctrl:
            st.markdown(f"**Selected File:** `{st.session_state.get('uploaded_filename')}`")
            compute_gradcam = st.checkbox("Compute Grad-CAM visual heatmaps", value=True)
            compute_windows = st.checkbox(
                "Compute exploratory window scores", value=True
            )
            run_disabled = ckpt_selection["ready"] != "true"
            if st.button(
                "Run Multimodal Analysis",
                type="primary",
                disabled=run_disabled,
                use_container_width=True,
            ):
                with st.spinner("Extracting media, running models, and generating explanations..."):
                    try:
                        analyzer = load_analyzer_cached(
                            ckpt_selection["fusion_ckpt"],
                            ckpt_selection["visual_ckpt"],
                            ckpt_selection["audio_ckpt"],
                            ckpt_selection["sync_ckpt"],
                        )
                        result, artifacts = analyzer.analyze(
                            video_path_str,
                            compute_gradcam=compute_gradcam,
                            compute_windows=compute_windows,
                        )
                        st.session_state["analysis_result"] = result
                        st.session_state["analysis_artifacts"] = artifacts
                    except VideoValidationError as exc:
                        st.error(f"Video validation failed: {exc}")
                    except Exception as exc:
                        st.error(f"Analysis failed: {exc}")

    result = st.session_state.get("analysis_result")
    artifacts = st.session_state.get("analysis_artifacts")
    if result is None:
        return

    st.divider()
    st.subheader("Overall Prediction Summary")

    badge_cls = "ds-badge-real" if result.predicted_class == "BONAFIDE" else "ds-badge-fake"
    st.markdown(
        f'<span class="ds-badge {badge_cls}">Predicted Class: {result.predicted_class}</span> '
        f"— {result.predicted_description}",
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Synthetic Evidence Prob", f"{result.overall_manipulation_prob:.1%}")
    m2.metric("Visual Synthetic Score", f"{result.visual_synthetic_prob:.1%}")
    m3.metric(
        "Audio Synthetic Score",
        f"{result.audio_synthetic_prob:.1%}" if result.quality.audio_available else "N/A (No Audio)",
    )
    m4.metric(
        "AV Correspondence",
        f"{result.sync_consistency_prob:.1%}" if result.quality.audio_available else "N/A",
    )

    st.markdown("#### VCapAV Category Probability Distribution")
    prob_df = pd.DataFrame(
        {
            "Category": list(result.class_probabilities.keys()),
            "Probability": list(result.class_probabilities.values()),
        }
    ).set_index("Category")
    st.bar_chart(prob_df)

    if result.warnings:
        with st.expander("Pipeline Warnings & Diagnostics", expanded=False):
            for warn in result.warnings:
                st.warning(warn)

    render_report_downloads(result, artifacts)
