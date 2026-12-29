"""Downloadable JSON, Markdown, and self-contained HTML analysis reports."""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from deepshield.inference.aggregation import VideoAnalysisResult, VisualArtifactBundle


def _rgb_to_data_uri(rgb: np.ndarray) -> str:
    img = Image.fromarray(rgb.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _fig_to_data_uri(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _render_probs_and_gates_chart(result: VideoAnalysisResult) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3))

    cls_names = list(result.class_probabilities.keys())
    cls_vals = [result.class_probabilities[k] for k in cls_names]
    axes[0].barh(cls_names, cls_vals, color="#2563eb")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_title("Class Probabilities")
    axes[0].grid(axis="x", alpha=0.3)

    g_names = ["Visual", "Audio", "Sync"]
    g_vals = [
        result.modality_weights["visual"],
        result.modality_weights["audio"],
        result.modality_weights["sync"],
    ]
    axes[1].bar(g_names, g_vals, color=["#2563eb", "#0d9488", "#d97706"])
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("Modality Reliability Gates")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return _fig_to_data_uri(fig)


def _render_window_chart(result: VideoAnalysisResult) -> str | None:
    if not result.exploratory_windows:
        return None
    fig, ax = plt.subplots(figsize=(8.5, 2.8))
    xs = [f"{w.start_sec:.1f}-{w.end_sec:.1f}s" for w in result.exploratory_windows]
    ys = [w.combined_suspiciousness for w in result.exploratory_windows]
    ax.plot(xs, ys, marker="o", lw=2, color="#dc2626", label="Combined (Exploratory)")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Exploratory Window-Level Suspiciousness (Not Validated Localization)")
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return _fig_to_data_uri(fig)


def build_analysis_report_json(result: VideoAnalysisResult) -> str:
    """Serialize `VideoAnalysisResult` to formatted JSON."""
    return json.dumps(result.model_dump(mode="json"), indent=2)


def build_analysis_report_markdown(result: VideoAnalysisResult) -> str:
    """Render a structured Markdown analysis report."""
    m = result.video_metadata
    q = result.quality
    lines = [
        f"# DeepShield AI — Analysis Report ({m.filename})",
        "*A Multimodal Deepfake Detection System for AI-Generated Environmental Audio and Video*",
        "",
        f"> **Evidence Notice**: {result.evidence_disclaimer}",
        "",
        "## 1. Video Metadata",
        f"- **File**: `{m.filename}` ({m.file_size_bytes:,} bytes)",
        f"- **Resolution / FPS**: {m.width}×{m.height} @ {m.fps:.2f} FPS",
        f"- **Duration / Decoded Frames**: {m.duration_sec:.2f}s ({m.decoded_frames} frames)",
        f"- **Audio Stream Available**: {m.has_audio}",
        "",
        "## 2. Classification & Modality Scores",
        f"- **Predicted Class**: `{result.predicted_class}` ({result.predicted_description})",
        f"- **Model Manipulation Evidence Probability**: {result.overall_manipulation_prob:.4f}",
        f"- **Visual Synthetic Score**: {result.visual_synthetic_prob:.4f}",
        f"- **Audio Synthetic Score**: {result.audio_synthetic_prob:.4f}",
        f"- **Audio-Visual Correspondence Score**: {result.sync_consistency_prob:.4f}",
        f"- **Modality Gates**: visual={result.modality_weights['visual']:.3f}, "
        f"audio={result.modality_weights['audio']:.3f}, sync={result.modality_weights['sync']:.3f}",
        "",
        "### Class Probabilities",
    ]
    for cname, prob in result.class_probabilities.items():
        lines.append(f"- `{cname}`: {prob:.4f}")

    lines.extend(
        [
            "",
            "## 3. Modality Quality Diagnostics",
            f"- **Visual Scene Quality Score**: {q.visual_quality_score:.4f} "
            f"(valid frames={q.valid_frame_ratio:.2%}, sharpness={q.mean_blur_laplacian:.1f}, motion={q.mean_temporal_motion:.3f})",
            f"- **Audio Quality Score**: {q.audio_quality_score:.4f} "
            f"(available={q.audio_available}, RMS={q.rms_db:.1f} dB, silence={q.silence_ratio:.2f}, flatness={q.spectral_flatness:.3f})",
            "",
            "## 4. Limitations & Caveats",
            f"- {result.evidence_disclaimer}",
            f"- {result.window_disclaimer}",
            "- Audio-visual correspondence mismatch alone does not constitute proof of synthetic manipulation.",
        ]
    )
    if result.warnings:
        lines.extend(["", "### Runtime Warnings"])
        for w in result.warnings:
            lines.append(f"- {w}")
    return "\n".join(lines) + "\n"


def build_analysis_report_html(
    result: VideoAnalysisResult,
    artifacts: VisualArtifactBundle | None = None,
) -> str:
    """Render a self-contained HTML report with embedded PNG visualizations."""
    m = result.video_metadata
    q = result.quality
    probs_uri = _render_probs_and_gates_chart(result)
    win_uri = _render_window_chart(result)

    gradcam_html = ""
    if artifacts is not None and artifacts.gradcam_overlays_rgb is not None:
        cards = []
        for idx, overlay in zip(artifacts.gradcam_frame_indices, artifacts.gradcam_overlays_rgb):
            uri = _rgb_to_data_uri(overlay)
            cards.append(
                f'<div class="card"><img src="{uri}" alt="Grad-CAM frame {idx}"/><p>Frame {idx}</p></div>'
            )
        gradcam_html = f"<h3>Grad-CAM Visual Scene Attention Overlays</h3><div class='grid'>{''.join(cards)}</div>"

    spec_html = ""
    if artifacts is not None and artifacts.spectrogram_rgb is not None:
        spec_uri = _rgb_to_data_uri(artifacts.spectrogram_rgb)
        spec_html = f"<h3>Audio Log-Mel Spectrogram</h3><img class='wide' src='{spec_uri}' alt='Log-Mel Spectrogram'/>"

    win_html = (
        f"<h3>Exploratory Window-Level Suspiciousness</h3>"
        f"<p class='note'>{html.escape(result.window_disclaimer)}</p>"
        f"<img class='wide' src='{win_uri}' alt='Window Timeline'/>"
        if win_uri
        else ""
    )

    notes_li = "".join(
        f"<li>{html.escape(n)}</li>"
        for n in result.fusion_explanation.get("interpretation_notes", [])
    )
    warnings_li = "".join(f"<li>{html.escape(w)}</li>" for w in result.warnings)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>DeepShield AI Report — {html.escape(m.filename)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 2rem auto; max-width: 960px; color: #0f172a; line-height: 1.5; }}
    .banner {{ background: #fef3c7; border-left: 4px solid #d97706; padding: 0.9rem 1rem; margin-bottom: 1.5rem; }}
    .note {{ color: #475569; font-size: 0.92rem; }}
    table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 0.5rem 0.75rem; text-align: left; }}
    th {{ background: #f8fafc; }}
    .wide {{ max-width: 100%; border: 1px solid #e2e8f0; border-radius: 6px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.75rem; }}
    .card {{ border: 1px solid #e2e8f0; border-radius: 6px; padding: 0.5rem; text-align: center; }}
    .card img {{ max-width: 100%; border-radius: 4px; }}
  </style>
</head>
<body>
  <h1>DeepShield AI — Analysis Report</h1>
  <p class="note">A Multimodal Deepfake Detection System for AI-Generated Environmental Audio and Video</p>
  <div class="banner"><strong>Model-Generated Evidence Notice:</strong> {html.escape(result.evidence_disclaimer)}</div>

  <h2>1. Video Metadata</h2>
  <table>
    <tr><th>Filename</th><td>{html.escape(m.filename)}</td><th>Resolution</th><td>{m.width}×{m.height} @ {m.fps:.2f} FPS</td></tr>
    <tr><th>Duration</th><td>{m.duration_sec:.2f}s ({m.decoded_frames} frames)</td><th>Audio Available</th><td>{m.has_audio}</td></tr>
    <tr><th>File Size</th><td>{m.file_size_bytes:,} bytes</td><th>Probe Backend</th><td>{html.escape(m.probe_backend)}</td></tr>
  </table>

  <h2>2. Multimodal Prediction Summary</h2>
  <table>
    <tr><th>Predicted Class</th><td><strong>{html.escape(result.predicted_class)}</strong> — {html.escape(result.predicted_description)}</td></tr>
    <tr><th>Overall Manipulation Evidence Prob</th><td>{result.overall_manipulation_prob:.4f}</td></tr>
    <tr><th>Visual / Audio / Sync Scores</th><td>Visual Synthetic: {result.visual_synthetic_prob:.4f} | Audio Synthetic: {result.audio_synthetic_prob:.4f} | AV Correspondence: {result.sync_consistency_prob:.4f}</td></tr>
    <tr><th>RAGMF Modality Gates</th><td>Visual: {result.modality_weights['visual']:.3f} | Audio: {result.modality_weights['audio']:.3f} | Sync: {result.modality_weights['sync']:.3f}</td></tr>
  </table>
  <img class="wide" src="{probs_uri}" alt="Class Probabilities and Modality Gates" />

  <h2>3. Modality Quality Information</h2>
  <table>
    <tr><th>Visual Scene Quality Score</th><td>{q.visual_quality_score:.4f}</td><th>Scene Stats</th><td>valid={q.valid_frame_ratio:.2%}, sharpness={q.mean_blur_laplacian:.1f}, motion={q.mean_temporal_motion:.3f}</td></tr>
    <tr><th>Audio Quality Score</th><td>{q.audio_quality_score:.4f}</td><th>Audio Stats</th><td>RMS={q.rms_db:.1f} dB, silence={q.silence_ratio:.2%}, SNR proxy={q.spectral_snr_proxy_db:.1f} dB</td></tr>
  </table>

  <h2>4. Explainability &amp; Visualisations</h2>
  {gradcam_html}
  {spec_html}
  {win_html}

  <h2>5. Interpretation &amp; Limitations</h2>
  <ul>{notes_li}</ul>
  {"<h3>Runtime Warnings</h3><ul>" + warnings_li + "</ul>" if warnings_li else ""}
</body>
</html>
"""


def save_analysis_reports(
    result: VideoAnalysisResult,
    artifacts: VisualArtifactBundle | None,
    output_dir: Path | str,
    stem: str | None = None,
) -> dict[str, Path]:
    """Save JSON, Markdown, and HTML analysis reports to `output_dir`."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    prefix = stem or Path(result.video_metadata.filename).stem

    json_p = out / f"{prefix}_report.json"
    md_p = out / f"{prefix}_report.md"
    html_p = out / f"{prefix}_report.html"

    json_p.write_text(build_analysis_report_json(result), encoding="utf-8")
    md_p.write_text(build_analysis_report_markdown(result), encoding="utf-8")
    html_p.write_text(build_analysis_report_html(result, artifacts), encoding="utf-8")
    return {"json": json_p, "markdown": md_p, "html": html_p}
