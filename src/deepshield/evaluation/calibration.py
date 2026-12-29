"""Model probability calibration metrics (ECE, MCE, Brier score, reliability bins)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def compute_calibration_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_probs: Sequence[Sequence[float]] | np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute ECE, MCE, multiclass Brier score, and reliability-diagram bins."""
    targets = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_probs, dtype=np.float64)
    if targets.size == 0:
        raise ValueError("Cannot compute calibration on empty arrays.")

    if probs.ndim == 1:
        probs = np.stack([1.0 - probs, probs], axis=1)

    num_classes = probs.shape[1]
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accuracies = (preds == targets).astype(np.float64)

    one_hot = np.eye(num_classes, dtype=np.float64)[targets]
    brier_score = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_centers: list[float] = []
    bin_accs: list[float | None] = []
    bin_confs: list[float | None] = []
    bin_counts: list[int] = []

    n = float(targets.size)
    for idx in range(n_bins):
        lo, hi = bin_edges[idx], bin_edges[idx + 1]
        if idx == 0:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences > lo) & (confidences <= hi)

        count = int(np.sum(in_bin))
        bin_centers.append(round(float(0.5 * (lo + hi)), 4))
        bin_counts.append(count)

        if count > 0:
            acc_bin = float(np.mean(accuracies[in_bin]))
            conf_bin = float(np.mean(confidences[in_bin]))
            gap = abs(acc_bin - conf_bin)
            ece += (count / n) * gap
            mce = max(mce, gap)
            bin_accs.append(round(acc_bin, 6))
            bin_confs.append(round(conf_bin, 6))
        else:
            bin_accs.append(None)
            bin_confs.append(None)

    return {
        "n_bins": int(n_bins),
        "num_samples": int(targets.size),
        "ece": round(float(ece), 6),
        "mce": round(float(mce), 6),
        "brier_score": round(float(brier_score), 6),
        "bin_centers": bin_centers,
        "bin_accuracies": bin_accs,
        "bin_confidences": bin_confs,
        "bin_counts": bin_counts,
    }
