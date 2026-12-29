"""Matplotlib/Seaborn visualization generators for reports and figures."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import auc, precision_recall_curve, roc_curve


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]] | np.ndarray,
    class_names: Sequence[str],
    title: str,
    output_path: Path | str,
) -> Path:
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        np.asarray(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=list(class_names),
        yticklabels=list(class_names),
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_model_comparison(
    ablation_rows: list[dict[str, Any]],
    output_path: Path | str,
) -> Path:
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    names = [str(r["experiment"]) for r in ablation_rows]
    accs = [float(r["accuracy"] or 0.0) for r in ablation_rows]
    f1s = [float(r["macro_f1"] or 0.0) for r in ablation_rows]

    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, accs, width, label="Accuracy", color="#2563eb")
    ax.bar(x + width / 2, f1s, width, label="Macro F1", color="#0d9488")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model & Ablation Comparison (Accuracy vs Macro-F1)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_roc_and_pr_curves(
    y_true: Sequence[int] | np.ndarray,
    y_probs: Sequence[Sequence[float]] | np.ndarray,
    class_names: Sequence[str],
    output_dir: Path | str,
    prefix: str = "ragmf",
) -> tuple[Path, Path]:
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(y_probs, dtype=np.float64)

    # ROC Curves (One-vs-Rest)
    roc_path = out_dir / f"{prefix}_roc_curves.png"
    fig_roc, ax_roc = plt.subplots(figsize=(6.5, 5.5))
    for c_idx, cname in enumerate(class_names):
        y_bin = (targets == c_idx).astype(np.int64)
        if np.unique(y_bin).size < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin, probs[:, c_idx])
        roc_auc = auc(fpr, tpr)
        ax_roc.plot(fpr, tpr, lw=2, label=f"{cname} (AUC={roc_auc:.3f})")
    ax_roc.plot([0, 1], [0, 1], "k--", lw=1)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title(f"{prefix} — ROC Curves (One-vs-Rest)")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(alpha=0.3)
    fig_roc.tight_layout()
    fig_roc.savefig(roc_path, dpi=200)
    plt.close(fig_roc)

    # Precision-Recall Curves (One-vs-Rest)
    pr_path = out_dir / f"{prefix}_pr_curves.png"
    fig_pr, ax_pr = plt.subplots(figsize=(6.5, 5.5))
    for c_idx, cname in enumerate(class_names):
        y_bin = (targets == c_idx).astype(np.int64)
        if np.unique(y_bin).size < 2:
            continue
        prec, rec, _ = precision_recall_curve(y_bin, probs[:, c_idx])
        pr_auc = auc(rec, prec)
        ax_pr.plot(rec, prec, lw=2, label=f"{cname} (AUC={pr_auc:.3f})")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title(f"{prefix} — Precision-Recall Curves")
    ax_pr.legend(loc="lower left")
    ax_pr.grid(alpha=0.3)
    fig_pr.tight_layout()
    fig_pr.savefig(pr_path, dpi=200)
    plt.close(fig_pr)

    return roc_path, pr_path


def plot_robustness_curves(
    robustness_results: dict[str, Any],
    output_path: Path | str,
) -> Path:
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = robustness_results.get("results", [])
    perturbations = [p for p in ("compression", "resolution", "audio_noise", "desync") if any(r["perturbation"] == p for r in rows)]
    if not perturbations:
        perturbations = ["clean"]

    fig, axes = plt.subplots(1, len(perturbations), figsize=(4.5 * len(perturbations), 4.2), sharey=True)
    if len(perturbations) == 1:
        axes = [axes]

    models = sorted({str(r["model"]) for r in rows})
    for ax, pert in zip(axes, perturbations):
        for model in models:
            sub = [r for r in rows if r["perturbation"] == pert and r["model"] == model]
            if not sub:
                continue
            x_labels = [str(r["level"]) for r in sub]
            y_vals = [float(r["macro_f1"] or 0.0) for r in sub]
            ax.plot(x_labels, y_vals, marker="o", lw=2, label=model)
        ax.set_title(pert.replace("_", " ").title())
        ax.set_xlabel("Severity / Level")
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Macro F1")
    fig.suptitle("Robustness Evaluation Under Controlled Perturbations")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_calibration_curve(
    calibration_dict: dict[str, Any],
    title: str,
    output_path: Path | str,
) -> Path:
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    centers = calibration_dict["bin_centers"]
    accs = calibration_dict["bin_accuracies"]
    valid_x = [c for c, a in zip(centers, accs) if a is not None]
    valid_y = [float(a) for a in accs if a is not None]

    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly Calibrated")
    if valid_x:
        ax.plot(valid_x, valid_y, marker="s", lw=2, color="#2563eb", label=f"Model (ECE={calibration_dict['ece']:.3f})")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_ragmf_gate_weights(
    y_true: Sequence[int] | np.ndarray,
    modality_weights: Sequence[Sequence[float]] | np.ndarray,
    class_names: Sequence[str],
    output_path: Path | str,
) -> Path:
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    targets = np.asarray(y_true, dtype=np.int64)
    weights = np.asarray(modality_weights, dtype=np.float64)

    means = np.zeros((len(class_names), 3), dtype=np.float64)
    for c_idx in range(len(class_names)):
        mask = targets == c_idx
        if np.any(mask):
            means[c_idx] = np.mean(weights[mask], axis=0)

    x = np.arange(len(class_names))
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    ax.bar(x, means[:, 0], label="Visual Gate", color="#2563eb")
    ax.bar(x, means[:, 1], bottom=means[:, 0], label="Audio Gate", color="#0d9488")
    ax.bar(x, means[:, 2], bottom=means[:, 0] + means[:, 1], label="Sync Gate", color="#d97706")
    ax.set_xticks(x)
    ax.set_xticklabels(list(class_names), rotation=15)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Mean Modality Weight")
    ax.set_title("RAGMF Learned Modality Weights by Manipulation Class")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out
