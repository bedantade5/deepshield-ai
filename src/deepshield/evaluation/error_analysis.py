"""Structured error-analysis reports for misclassified multimodal predictions."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def generate_error_analysis_report(
    predictions_csv: Path | str,
    manifest_csv: Path | str | None = None,
    cache_index_csv: Path | str | None = None,
    output_dir: Path | str = "artifacts/reports",
    run_name: str = "ragmf_full",
    max_examples: int = 25,
) -> dict[str, Any]:
    """Analyze misclassifications by class, quality, metadata, and RAGMF gates."""
    pred_df = pd.read_csv(predictions_csv)
    if manifest_csv is not None and Path(manifest_csv).is_file():
        man_df = pd.read_csv(manifest_csv)
        meta_cols = [
            c
            for c in (
                "sample_id",
                "source_id",
                "video_source_id",
                "generation_paradigm",
                "video_generator",
                "audio_generator",
                "source_category",
                "relative_path",
            )
            if c in man_df.columns
        ]
        pred_df = pred_df.merge(man_df[meta_cols], on="sample_id", how="left")

    if cache_index_csv is not None and Path(cache_index_csv).is_file():
        idx_df = pd.read_csv(cache_index_csv)
        q_cols = [
            c
            for c in (
                "sample_id",
                "visual_available",
                "audio_available",
                "visual_quality_score",
                "audio_quality_score",
            )
            if c in idx_df.columns
        ]
        pred_df = pred_df.merge(idx_df[q_cols], on="sample_id", how="left")

    prob_cols = [c for c in pred_df.columns if c.startswith("prob_")]
    if prob_cols:
        pred_df["max_prob"] = pred_df[prob_cols].max(axis=1)
    else:
        pred_df["max_prob"] = 1.0

    pred_df["is_correct"] = pred_df["target"] == pred_df["pred_label"]
    errors_df = pred_df[~pred_df["is_correct"]].copy()

    confusion_pairs = Counter(
        f"{row['target_name']} -> {row['pred_name']}"
        for _, row in errors_df.iterrows()
    )

    per_class_error_rate: dict[str, dict[str, Any]] = {}
    for cls_name, grp in pred_df.groupby("target_name"):
        total_c = int(len(grp))
        err_c = int((~grp["is_correct"]).sum())
        per_class_error_rate[str(cls_name)] = {
            "total": total_c,
            "errors": err_c,
            "error_rate": round(err_c / float(total_c), 4) if total_c else 0.0,
        }

    gate_summary: dict[str, Any] = {}
    gate_cols = [c for c in ("gate_visual", "gate_audio", "gate_sync") if c in pred_df.columns]
    if gate_cols:
        correct_df = pred_df[pred_df["is_correct"]]
        gate_summary = {
            "correct_mean_gates": {
                c: round(float(correct_df[c].mean()), 4) if len(correct_df) else None
                for c in gate_cols
            },
            "error_mean_gates": {
                c: round(float(errors_df[c].mean()), 4) if len(errors_df) else None
                for c in gate_cols
            },
        }

    quality_breakdown: dict[str, Any] = {}
    for q_col in ("visual_quality_score", "audio_quality_score"):
        if q_col in pred_df.columns and pred_df[q_col].notna().any():
            correct_q = pred_df.loc[pred_df["is_correct"], q_col].dropna()
            error_q = pred_df.loc[~pred_df["is_correct"], q_col].dropna()
            quality_breakdown[q_col] = {
                "correct_mean": round(float(correct_q.mean()), 4) if len(correct_q) else None,
                "error_mean": round(float(error_q.mean()), 4) if len(error_q) else None,
            }

    top_failures = (
        errors_df.sort_values("max_prob", ascending=False)
        .head(max_examples)
        .fillna("")
        .to_dict(orient="records")
    )

    report = {
        "run_name": run_name,
        "total_samples": int(len(pred_df)),
        "total_errors": int(len(errors_df)),
        "overall_accuracy": round(float(pred_df["is_correct"].mean()), 4) if len(pred_df) else 0.0,
        "per_class_error_rate": per_class_error_rate,
        "top_confusion_pairs": dict(confusion_pairs.most_common(10)),
        "gate_summary": gate_summary,
        "quality_breakdown": quality_breakdown,
        "top_confident_errors": top_failures,
    }

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{run_name}_error_analysis.json"
    md_path = out_dir / f"{run_name}_error_analysis.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        f"# Error Analysis Report — {run_name}",
        "",
        f"- **Samples evaluated**: {report['total_samples']}",
        f"- **Misclassified**: {report['total_errors']}",
        f"- **Accuracy**: {report['overall_accuracy']:.4f}",
        "",
        "## Per-Class Error Rates",
        "| Class | Total | Errors | Error Rate |",
        "| --- | --- | --- | --- |",
    ]
    for cname, stats in per_class_error_rate.items():
        md_lines.append(
            f"| {cname} | {stats['total']} | {stats['errors']} | {stats['error_rate']:.4f} |"
        )
    if confusion_pairs:
        md_lines.extend(["", "## Top Confusion Pairs"])
        for pair, count in confusion_pairs.most_common(10):
            md_lines.append(f"- `{pair}`: {count}")

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report
