"""Page 4: Architecture, Methodology, Experimental Comparisons & Limitations."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from deepshield.config import ProjectConfig


def render_model_info_page(cfg: ProjectConfig) -> None:
    st.title("Model Architecture, Methodology & Experiments")

    st.markdown(
        """
        ### DeepShield AI
        **A Multimodal Deepfake Detection System for AI-Generated Environmental Audio and Video**

        DeepShield AI analyzes synthetic environmental audio and audio-visual inconsistencies on **VCapAV** across four components:
        1. **Visual Scene Branch**: Letterboxed RGB scene sampling, motion/sharpness profiling, CNN frame extraction (Xception / EfficientNet), and bidirectional GRU temporal modeling.
        2. **Environmental Audio Branch**: Mono 16 kHz audio extraction, Log-Mel spectrogram computation, and a 2D Residual CNN (with optional Wav2Vec2 comparison).
        3. **Audio–Visual Correspondence Branch**: Spatiotemporal scene encoder paired with environmental spectrogram features trained via matched vs. temporally shifted audio-scene pairs.
        4. **Reliability-Aware Gated Multimodal Fusion (RAGMF)**: Combines visual, audio, and correspondence embeddings with explicit scene/audio quality indicators to predict five VCapAV categories (`BONAFIDE`, `SYNTHETIC_AUDIO_T2A`, `SYNTHETIC_AUDIO_V2A`, `SYNTHETIC_VIDEO_T2V`, `SYNTHETIC_AV`) plus auxiliary modality probabilities.
        """
    )

    st.divider()
    st.subheader("Experimental Results & Comparisons")
    reports_dir = cfg.paths.reports_dir
    figures_dir = cfg.paths.figures_dir

    ablation_csv = reports_dir / "ablation_table.csv"
    if ablation_csv.is_file():
        st.markdown("#### Model & Ablation Comparison Table")
        st.dataframe(pd.read_csv(ablation_csv), use_container_width=True)
    else:
        st.info(
            "No saved `ablation_table.csv` found in `artifacts/reports/` yet. "
            "Run `python scripts/run_experiments.py` on your VCapAV subset to populate experimental tables."
        )

    robustness_json = reports_dir / "robustness_results.json"
    if robustness_json.is_file():
        st.markdown("#### Robustness Evaluation Results")
        rob = json.loads(robustness_json.read_text(encoding="utf-8"))
        st.dataframe(pd.DataFrame(rob.get("results", [])), use_container_width=True)

    gen_json = reports_dir / "generalization_report.json"
    if gen_json.is_file():
        st.markdown("#### Intra-Dataset Generalisation Report")
        st.json(json.loads(gen_json.read_text(encoding="utf-8")))

    fig_files = sorted(figures_dir.glob("*.png")) if figures_dir.is_dir() else []
    if fig_files:
        st.markdown("#### Generated Evaluation Figures")
        for idx in range(0, len(fig_files), 2):
            cols = st.columns(2)
            for col, fig_p in zip(cols, fig_files[idx : idx + 2]):
                col.image(str(fig_p), caption=fig_p.name, use_column_width=True)

    st.divider()
    st.subheader("Scope & Scientific Limitations")
    st.markdown(
        """
        - **Primary Dataset**: Trained and evaluated solely on **VCapAV** (`WailyWang/VCapAV` on Hugging Face / Zenodo `15498946`); external-dataset generalisation is not claimed.
        - **No Validated Temporal Localisation**: VCapAV clips are paired global segments without validated frame-level manipulation timestamps. Window-level scores are strictly exploratory.
        - **Correspondence Mismatch Is Not Proof**: Audio–visual desynchronisation or mismatch is used as an auxiliary consistency cue, never standalone proof of synthetic media.
        - **Model-Generated Evidence**: Outputs reflect statistical probabilities and require human or forensic verification before high-stakes use.
        """
    )
