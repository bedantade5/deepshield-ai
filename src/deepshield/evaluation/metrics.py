"""Binary and macro-averaged classification metrics using scikit-learn."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_binary_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary and macro-averaged metrics from ground-truth and probabilities."""
    targets = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_prob, dtype=np.float64)

    if targets.size == 0:
        raise ValueError("Cannot compute metrics on an empty prediction array.")
    if targets.shape[0] != probs.shape[0]:
        raise ValueError("y_true and y_prob must have identical length.")

    preds = (probs >= threshold).astype(np.int64)
    unique_classes = np.unique(targets)

    acc = float(accuracy_score(targets, preds))
    bal_acc = float(balanced_accuracy_score(targets, preds))

    prec_bin = float(precision_score(targets, preds, pos_label=1, zero_division=0))
    rec_bin = float(recall_score(targets, preds, pos_label=1, zero_division=0))
    f1_bin = float(f1_score(targets, preds, pos_label=1, zero_division=0))

    macro_prec = float(precision_score(targets, preds, average="macro", zero_division=0))
    macro_rec = float(recall_score(targets, preds, average="macro", zero_division=0))
    macro_f1 = float(f1_score(targets, preds, average="macro", zero_division=0))

    cm = confusion_matrix(targets, preds, labels=[0, 1]).tolist()

    roc_auc: float | None = None
    pr_auc: float | None = None
    if unique_classes.size >= 2:
        roc_auc = float(roc_auc_score(targets, probs))
        pr_auc = float(average_precision_score(targets, probs))

    return {
        "num_samples": int(targets.size),
        "positive_count": int(np.sum(targets == 1)),
        "negative_count": int(np.sum(targets == 0)),
        "threshold": float(threshold),
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "precision": round(prec_bin, 6),
        "recall": round(rec_bin, 6),
        "f1": round(f1_bin, 6),
        "macro_precision": round(macro_prec, 6),
        "macro_recall": round(macro_rec, 6),
        "macro_f1": round(macro_f1, 6),
        "roc_auc": round(roc_auc, 6) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 6) if pr_auc is not None else None,
        "confusion_matrix": cm,  # [[TN, FP], [FN, TP]]
    }


def compute_multiclass_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_probs: Sequence[Sequence[float]] | np.ndarray,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute 4-class, macro-averaged, and per-class evaluation metrics."""
    targets = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_probs, dtype=np.float64)

    if targets.size == 0:
        raise ValueError("Cannot compute metrics on an empty prediction array.")
    if probs.ndim != 2 or probs.shape[0] != targets.shape[0]:
        raise ValueError("y_probs must have shape [N, num_classes] matching y_true.")

    num_classes = probs.shape[1]
    names = (
        list(class_names)
        if class_names is not None
        else [f"class_{i}" for i in range(num_classes)]
    )
    preds = np.argmax(probs, axis=1)
    labels_idx = list(range(num_classes))

    acc = float(accuracy_score(targets, preds))
    bal_acc = float(balanced_accuracy_score(targets, preds))
    macro_prec = float(precision_score(targets, preds, labels=labels_idx, average="macro", zero_division=0))
    macro_rec = float(recall_score(targets, preds, labels=labels_idx, average="macro", zero_division=0))
    macro_f1 = float(f1_score(targets, preds, labels=labels_idx, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(targets, preds, labels=labels_idx, average="weighted", zero_division=0))

    per_prec = precision_score(targets, preds, labels=labels_idx, average=None, zero_division=0)
    per_rec = recall_score(targets, preds, labels=labels_idx, average=None, zero_division=0)
    per_f1 = f1_score(targets, preds, labels=labels_idx, average=None, zero_division=0)
    cm = confusion_matrix(targets, preds, labels=labels_idx).tolist()

    per_class: dict[str, dict[str, Any]] = {}
    roc_aucs: list[float] = []
    pr_aucs: list[float] = []

    for c_idx, cname in enumerate(names):
        y_bin = (targets == c_idx).astype(np.int64)
        c_probs = probs[:, c_idx]
        c_roc: float | None = None
        c_pr: float | None = None
        if np.unique(y_bin).size >= 2:
            c_roc = float(roc_auc_score(y_bin, c_probs))
            c_pr = float(average_precision_score(y_bin, c_probs))
            roc_aucs.append(c_roc)
            pr_aucs.append(c_pr)

        per_class[cname] = {
            "support": int(np.sum(y_bin)),
            "precision": round(float(per_prec[c_idx]), 6),
            "recall": round(float(per_rec[c_idx]), 6),
            "f1": round(float(per_f1[c_idx]), 6),
            "roc_auc_ovr": round(c_roc, 6) if c_roc is not None else None,
            "pr_auc_ovr": round(c_pr, 6) if c_pr is not None else None,
        }

    return {
        "num_samples": int(targets.size),
        "class_names": names,
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "macro_precision": round(macro_prec, 6),
        "macro_recall": round(macro_rec, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "roc_auc_ovr_macro": round(float(np.mean(roc_aucs)), 6) if roc_aucs else None,
        "pr_auc_macro": round(float(np.mean(pr_aucs)), 6) if pr_aucs else None,
        "confusion_matrix": cm,
        "per_class": per_class,
    }
