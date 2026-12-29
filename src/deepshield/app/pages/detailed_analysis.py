"""Page 2: Detailed Modality Outputs, Quality Metrics, Grad-CAM, and Spectrograms."""

from __future__ import annotations

import pandas as pd
import streamlit as st


def render_detailed_analysis_page() -> None:
    st.title("Detailed Modality & Explainability Analysis")

    result = st.session_state.get("analysis_result")
    artifacts = st.session_state.get("analysis_artifacts")
    if result is None or artifacts is None:
        st.info("Upload and analyze a video on the **Video Analysis** page first.")
        return

    st.subheader("1. Independent Modality Scores & RAGMF Gates")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Modality Outputs**")
        st.write(
            {
                "visual_synthetic_prob": result.visual_synthetic_prob,
                "audio_synthetic_prob": result.audio_synthetic_prob,
                "sync_consistency_prob": result.sync_consistency_prob,
                "predicted_class": result.predicted_class,
            }
        )
    with c2:
        st.markdown("**Learned Fusion Modality Weights**")
        gate_df = pd.DataFrame(
            {
                "Modality": ["Visual", "Audio", "Sync"],
                "Gate Weight": [
                    result.modality_weights["visual"],
                    result.modality_weights["audio"],
                    result.modality_weights["sync"],
                ],
            }
        ).set_index("Modality")
        st.bar_chart(gate_df)

    for note in result.fusion_explanation.get("interpretation_notes", []):
        st.write(f"- {note}")

    st.divider()
    st.subheader("2. Input Modality Quality Diagnostics")
    q = result.quality
    q1, q2 = st.columns(2)
    with q1:
        st.markdown("**Visual Scene Quality**")
        st.metric("Visual Quality Score", f"{q.visual_quality_score:.3f}")
        st.json(
            {
                "resolution": f"{q.source_width}x{q.source_height}",
                "decoded_frames": q.decoded_frames_count,
                "valid_frame_ratio": q.valid_frame_ratio,
                "mean_temporal_motion": q.mean_temporal_motion,
                "mean_blur_laplacian": q.mean_blur_laplacian,
                "mean_brightness": q.mean_brightness,
            }
        )
    with q2:
        st.markdown("**Environmental Audio Quality**")
        st.metric("Audio Quality Score", f"{q.audio_quality_score:.3f}")
        st.json(
            {
                "audio_available": q.audio_available,
                "audio_reason": q.audio_reason,
                "sample_rate": q.sample_rate,
                "duration_sec": q.audio_duration_sec,
                "rms_db": q.rms_db,
                "silence_ratio": q.silence_ratio,
                "spectral_snr_proxy_db": q.spectral_snr_proxy_db,
                "spectral_flatness": q.spectral_flatness,
            }
        )

    st.divider()
    st.subheader("3. Grad-CAM Visual Scene Visualisation")
    if artifacts.gradcam_overlays_rgb is not None and len(artifacts.gradcam_frame_indices) > 0:
        st.caption(
            f"Grad-CAM target layer: `{artifacts.gradcam_layer_name}`. "
            "Warmer regions contributed most strongly to the visual manipulation logit."
        )
        cols = st.columns(len(artifacts.gradcam_frame_indices))
        for col, f_idx, overlay in zip(
            cols, artifacts.gradcam_frame_indices, artifacts.gradcam_overlays_rgb
        ):
            ts = (
                float(artifacts.video_timestamps_sec[f_idx])
                if f_idx < len(artifacts.video_timestamps_sec)
                else 0.0
            )
            col.image(overlay, caption=f"Frame {f_idx} ({ts:.2f}s)", use_column_width=True)
    else:
        st.warning("Grad-CAM overlays were not generated (disabled or no valid frames).")

    st.divider()
    st.subheader("4. Audio Log-Mel Spectrogram & Spectral Band Analysis")
    if artifacts.spectrogram_rgb is not None:
        st.image(artifacts.spectrogram_rgb, use_column_width=True)
    st.write("**Relative Band Energy Ratios:**", result.audio_band_energy)

    with st.expander("What Do These Scores Mean?"):
        st.markdown(
            """
            - **Visual Synthetic Score**: Probability from the visual CNN/GRU branch that scene appearance and motion contain synthetic generation artifacts (e.g., T2V).
            - **Audio Synthetic Score**: Probability from the Log-Mel CNN branch that environmental audio is synthesized (e.g., T2A or V2A).
            - **AV Correspondence Score**: Estimated probability that visual scene dynamics and environmental audio occur in natural temporal correspondence. Low correspondence alone does **not** prove synthetic manipulation (container offsets or ambient noise can shift alignment).
            - **RAGMF Gates**: Reliability-aware weights dynamically adjusting how much Visual, Audio, and Correspondence representations contribute based on input quality and availability.
            """
        )
