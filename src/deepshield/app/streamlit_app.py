"""Main Streamlit entrypoint for the DeepShield AI web dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_SRC_DIR = Path(__file__).resolve().parents[2]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from deepshield.app.components.ui import inject_base_styles, render_checkpoint_sidebar  # noqa: E402
from deepshield.app.pages.detailed_analysis import render_detailed_analysis_page  # noqa: E402
from deepshield.app.pages.model_info import render_model_info_page  # noqa: E402
from deepshield.app.pages.temporal_inspection import render_temporal_inspection_page  # noqa: E402
from deepshield.app.pages.video_analysis import render_video_analysis_page  # noqa: E402
from deepshield.config import load_config  # noqa: E402


def main() -> None:
    st.set_page_config(
        page_title="DeepShield AI — Multimodal Deepfake Detection",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_base_styles()

    cfg = load_config()
    expanded_root = cfg.paths.project_root / "artifacts" / "expanded"
    if expanded_root.is_dir():
        workspace_opts = [
            ("Expanded (242-source VCapAV)", expanded_root),
            ("Baseline (132-sample subset)", cfg.paths.artifacts_dir),
        ]
        selected_ws = st.sidebar.selectbox(
            "Experiment Workspace",
            options=workspace_opts,
            index=0,
            format_func=lambda item: item[0],
        )
        ws_root = selected_ws[1]
        if ws_root != cfg.paths.artifacts_dir:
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

    st.sidebar.title("DeepShield AI")
    st.sidebar.caption(
        "A Multimodal Deepfake Detection System for AI-Generated Environmental Audio and Video"
    )
    page = st.sidebar.radio(
        "Navigation",
        options=[
            "Video Analysis",
            "Detailed Analysis",
            "Temporal Inspection",
            "Model and Project Information",
        ],
    )
    ckpt_selection = render_checkpoint_sidebar(cfg)

    if page == "Video Analysis":
        render_video_analysis_page(cfg, ckpt_selection)
    elif page == "Detailed Analysis":
        render_detailed_analysis_page()
    elif page == "Temporal Inspection":
        render_temporal_inspection_page()
    else:
        render_model_info_page(cfg)


if __name__ == "__main__":
    main()
