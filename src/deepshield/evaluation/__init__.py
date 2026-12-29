"""Evaluation metrics and reporting helpers."""

from deepshield.evaluation.ablation import run_ablation_and_comparison_suite
from deepshield.evaluation.calibration import compute_calibration_metrics
from deepshield.evaluation.classification import (
    compare_binary_models,
    evaluate_binary_predictions,
    evaluate_multiclass_predictions,
)
from deepshield.evaluation.error_analysis import generate_error_analysis_report
from deepshield.evaluation.experiments import run_research_experiments
from deepshield.evaluation.generalization import (
    prepare_method_holdout_splits,
    save_generalization_report,
)
from deepshield.evaluation.metrics import (
    compute_binary_classification_metrics,
    compute_multiclass_classification_metrics,
)
from deepshield.evaluation.robustness import evaluate_robustness_suite
from deepshield.evaluation.visualization import (
    plot_calibration_curve,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_ragmf_gate_weights,
    plot_robustness_curves,
    plot_roc_and_pr_curves,
)

__all__ = [
    "compare_binary_models",
    "compute_binary_classification_metrics",
    "compute_calibration_metrics",
    "compute_multiclass_classification_metrics",
    "evaluate_binary_predictions",
    "evaluate_multiclass_predictions",
    "evaluate_robustness_suite",
    "generate_error_analysis_report",
    "plot_calibration_curve",
    "plot_confusion_matrix",
    "plot_model_comparison",
    "plot_ragmf_gate_weights",
    "plot_robustness_curves",
    "plot_roc_and_pr_curves",
    "prepare_method_holdout_splits",
    "run_ablation_and_comparison_suite",
    "run_research_experiments",
    "save_generalization_report",
]
