"""Page 3: Exploratory Window-Level Temporal Inspection."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from deepshield.inference.windowing import EXPLORATORY_WINDOW_DISCLAIMER


def render_temporal_inspection_page() -> None:
    st.title("Exploratory Temporal Inspection")
    st.warning(EXPLORATORY_WINDOW_DISCLAIMER)

    result = st.session_state.get("analysis_result")
    artifacts = st.session_state.get("analysis_artifacts")
    if result is None or artifacts is None:
        st.info("Upload and analyze a video on the **Video Analysis** page first.")
        return

    windows = result.exploratory_windows
    if not windows:
        st.info("No window-level scores were computed for this video.")
        return

    rows = [
        {
            "Interval": f"{w.start_sec:.2f}s - {w.end_sec:.2f}s",
            "Start (s)": w.start_sec,
            "End (s)": w.end_sec,
            "Visual Suspiciousness": w.visual_suspiciousness,
            "Sync Mismatch": w.sync_mismatch_score,
            "Combined (Exploratory)": w.combined_suspiciousness,
            "Valid": w.valid,
        }
        for w in windows
    ]
    df = pd.DataFrame(rows)

    st.subheader("Exploratory Window Suspiciousness Timeline")
    chart_cols = [
        c
        for c in ("Visual Suspiciousness", "Sync Mismatch", "Combined (Exploratory)")
        if df[c].notna().any()
    ]
    st.line_chart(df.set_index("Interval")[chart_cols])

    st.dataframe(df, use_container_width=True)

    st.divider()
    st.subheader("Inspect Specific Interval")
    selected_idx = st.selectbox(
        "Select time interval",
        options=list(range(len(windows))),
        format_func=lambda i: (
            f"Window {i}: {windows[i].start_sec:.2f}s - {windows[i].end_sec:.2f}s "
            f"(combined={windows[i].combined_suspiciousness:.3f})"
        ),
    )
    w = windows[selected_idx]
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Visual Suspiciousness",
        f"{w.visual_suspiciousness:.3f}" if w.visual_suspiciousness is not None else "N/A",
    )
    c2.metric(
        "Sync Mismatch",
        f"{w.sync_mismatch_score:.3f}" if w.sync_mismatch_score is not None else "N/A",
    )
    c3.metric("Combined (Exploratory)", f"{w.combined_suspiciousness:.3f}")

    rep_idx = w.representative_frame_idx
    if rep_idx is not None and rep_idx < len(artifacts.scene_crops):
        st.image(
            artifacts.scene_crops[rep_idx],
            caption=f"Sampled Scene Frame (frame {rep_idx})",
            use_column_width=True,
        )
