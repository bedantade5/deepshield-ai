"""Evaluation reporting, prediction export, and model comparison helpers."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from deepshield.data.labels import ID_TO_CLASS, VCapAVCategory
from deepshield.evaluation.metrics import (
    compute_binary_classification_metrics,
    compute_multiclass_classification_metrics,
)


def evaluate_binary_predictions(
    sample_ids: Sequence[str],
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float = 0.5,
    predictions_path: Path | str | None = None,
    report_path: Path | str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute evaluation metrics and optionally persist predictions CSV and JSON report."""
    metrics = compute_binary_classification_metrics(
        y_true=y_true,
        y_prob=y_prob,
        threshold=threshold,
    )
    report: dict[str, Any] = {
        "metrics": metrics,
        "metadata": metadata or {},
    }

    if predictions_path is not None:
        pred_file = Path(predictions_path).expanduser().resolve()
        pred_file.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(
            {
                "sample_id": list(sample_ids),
                "target": [int(y) for y in y_true],
                "prob_fake": [float(p) for p in y_prob],
                "pred_label": [int(float(p) >= threshold) for p in y_prob],
            }
        )
        df.to_csv(pred_file, index=False)

    if report_path is not None:
        rep_file = Path(report_path).expanduser().resolve()
        rep_file.parent.mkdir(parents=True, exist_ok=True)
        rep_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def compare_binary_models(
    results_by_name: dict[str, dict[str, Any]],
    output_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build a structured comparison table across multiple trained binary models."""
    rows: list[dict[str, Any]] = []
    for model_name, metrics in results_by_name.items():
        rows.append(
            {
                "model": model_name,
                "accuracy": metrics.get("accuracy"),
                "balanced_accuracy": metrics.get("balanced_accuracy"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1": metrics.get("f1"),
                "macro_f1": metrics.get("macro_f1"),
                "roc_auc": metrics.get("roc_auc"),
                "pr_auc": metrics.get("pr_auc"),
            }
        )

    payload = {
        "comparison": rows,
        "details": results_by_name,
    }
    if output_path is not None:
        out_file = Path(output_path).expanduser().resolve()
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def evaluate_multiclass_predictions(
    sample_ids: Sequence[str],
    y_true: Sequence[int],
    y_probs: Sequence[Sequence[float]] | np.ndarray,
    visual_probs: Sequence[float] | None = None,
    audio_probs: Sequence[float] | None = None,
    sync_probs: Sequence[float] | None = None,
    modality_weights: Sequence[Sequence[float]] | np.ndarray | None = None,
    predictions_path: Path | str | None = None,
    report_path: Path | str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute multiclass + auxiliary modality metrics and export prediction CSV / JSON report."""
    probs_np = np.asarray(y_probs, dtype=np.float64)
    class_names = [ID_TO_CLASS[i].value for i in range(probs_np.shape[1])]
    metrics = compute_multiclass_classification_metrics(
        y_true=y_true,
        y_probs=probs_np,
        class_names=class_names,
    )

    aux_metrics: dict[str, Any] = {}
    targets_np = np.asarray(y_true, dtype=np.int64)
    vis_synth_ids = [c.class_id for c in VCapAVCategory if c.video_is_synthetic]
    aud_synth_ids = [c.class_id for c in VCapAVCategory if c.audio_is_synthetic]
    if visual_probs is not None:
        vis_true = np.isin(targets_np, vis_synth_ids).astype(np.int64)
        aux_metrics["visual"] = compute_binary_classification_metrics(vis_true, visual_probs)
    if audio_probs is not None:
        aud_true = np.isin(targets_np, aud_synth_ids).astype(np.int64)
        aux_metrics["audio"] = compute_binary_classification_metrics(aud_true, audio_probs)

    report: dict[str, Any] = {
        "metrics": metrics,
        "auxiliary_metrics": aux_metrics,
        "metadata": metadata or {},
    }

    if predictions_path is not None:
        pred_file = Path(predictions_path).expanduser().resolve()
        pred_file.parent.mkdir(parents=True, exist_ok=True)
        preds = np.argmax(probs_np, axis=1)
        data: dict[str, Any] = {
            "sample_id": list(sample_ids),
            "target": targets_np.tolist(),
            "target_name": [ID_TO_CLASS[int(t)].value for t in targets_np],
            "pred_label": preds.tolist(),
            "pred_name": [ID_TO_CLASS[int(p)].value for p in preds],
        }
        for idx, cname in enumerate(class_names):
            data[f"prob_{cname}"] = probs_np[:, idx].tolist()
        if visual_probs is not None:
            data["visual_prob"] = list(visual_probs)
        if audio_probs is not None:
            data["audio_prob"] = list(audio_probs)
        if sync_probs is not None:
            data["sync_prob"] = list(sync_probs)
        if modality_weights is not None:
            w_np = np.asarray(modality_weights, dtype=np.float64)
            data["gate_visual"] = w_np[:, 0].tolist()
            data["gate_audio"] = w_np[:, 1].tolist()
            data["gate_sync"] = w_np[:, 2].tolist()
        pd.DataFrame(data).to_csv(pred_file, index=False)

    if report_path is not None:
        rep_file = Path(report_path).expanduser().resolve()
        rep_file.parent.mkdir(parents=True, exist_ok=True)
        rep_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
