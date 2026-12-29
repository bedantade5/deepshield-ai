"""End-to-end comparative, ablation, robustness, generalization, and plot runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from deepshield.config import (
    AudioModelConfig,
    ExperimentConfig,
    FusionModelConfig,
    ProjectConfig,
    SyncModelConfig,
    TrainingConfig,
    VisualModelConfig,
)
from deepshield.data.dataset import VCapAVMultimodalDataset, create_dataloader
from deepshield.data.labels import ID_TO_CLASS
from deepshield.data.manifest import load_manifest, save_manifest
from deepshield.data.schema import SplitName
from deepshield.evaluation.ablation import run_ablation_and_comparison_suite
from deepshield.evaluation.error_analysis import generate_error_analysis_report
from deepshield.evaluation.generalization import (
    prepare_generator_holdout_splits,
    save_generalization_report,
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
from deepshield.models.multitask_model import MultitaskMultimodalModel
from deepshield.preprocessing.cache import resolve_cache_root
from deepshield.utils.device import resolve_device


def run_research_experiments(
    project_config: ProjectConfig,
    manifest_path: Path | str | None = None,
    cache_root: Path | str | None = None,
    visual_config: VisualModelConfig | None = None,
    audio_config: AudioModelConfig | None = None,
    sync_config: SyncModelConfig | None = None,
    training_config: TrainingConfig | None = None,
    experiment_config: ExperimentConfig | None = None,
) -> dict[str, Any]:
    """Run full Part 4 comparative, ablation, robustness, generalization, and plot suite."""
    from deepshield.training.checkpoint import load_checkpoint
    from deepshield.training.train_fusion import train_fusion_model

    v_cfg = visual_config or project_config.visual_model
    a_cfg = audio_config or project_config.audio_model
    s_cfg = sync_config or project_config.sync_model
    t_cfg = training_config or project_config.training
    e_cfg = experiment_config or project_config.experiment

    resolved_manifest = (
        Path(manifest_path).expanduser().resolve()
        if manifest_path is not None
        else project_config.paths.manifests_dir / project_config.data.default_split_manifest_name
    )
    resolved_cache = (
        Path(cache_root).expanduser().resolve()
        if cache_root is not None
        else resolve_cache_root(project_config=project_config)
    )

    # 1. Ablation & baseline comparison suite
    ablation = run_ablation_and_comparison_suite(
        project_config=project_config,
        manifest_path=resolved_manifest,
        cache_root=resolved_cache,
        visual_config=v_cfg,
        audio_config=a_cfg,
        sync_config=s_cfg,
        training_config=t_cfg,
        experiment_config=e_cfg,
    )

    reports_dir = project_config.paths.reports_dir
    figures_dir = project_config.paths.figures_dir
    preds_dir = project_config.paths.predictions_dir
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 2. Plot model & ablation comparison
    plot_model_comparison(ablation["table"], figures_dir / "model_comparison.png")

    # 3. Robustness evaluation comparing concat vs RAGMF on identical test loader
    samples = load_manifest(resolved_manifest)
    ds_test = VCapAVMultimodalDataset(
        samples, resolved_cache, project_config.preprocessing, split=SplitName.TEST, modality="audiovisual"
    )
    robustness: dict[str, Any] | None = None
    if len(ds_test) > 0:
        test_loader = create_dataloader(
            ds_test, batch_size=t_cfg.batch_size, shuffle=False, num_workers=t_cfg.num_workers
        )
        device = resolve_device(t_cfg.device)
        models_to_probe: dict[str, MultitaskMultimodalModel] = {}

        for name in ("concat_fusion", "ragmf_full"):
            ckpt = ablation["fusion"][name]["checkpoint_path"]
            f_cfg = FusionModelConfig(
                fusion_type="concat" if name == "concat_fusion" else "ragmf",
                use_sync_branch=True,
                use_quality_gating=(name == "ragmf_full"),
                freeze_unimodal_encoders=bool(e_cfg.freeze_encoders_in_ablation),
                freeze_sync_encoder=bool(e_cfg.freeze_encoders_in_ablation),
            )
            m = MultitaskMultimodalModel(v_cfg, a_cfg, s_cfg, f_cfg).to(device)
            load_checkpoint(ckpt, model=m, map_location=device)
            models_to_probe[name] = m

        robustness = evaluate_robustness_suite(
            models_by_name=models_to_probe,
            test_loader=test_loader,
            device=device,
            experiment_config=e_cfg,
            sample_rate=project_config.preprocessing.audio.sample_rate,
            hop_length=project_config.preprocessing.audio.hop_length,
            output_path=reports_dir / "robustness_results.json",
        )
        plot_robustness_curves(robustness, figures_dir / "robustness_curves.png")

    # 4. RAGMF diagnostic plots & error analysis
    ragmf_res = ablation["fusion"]["ragmf_full"]
    ragmf_metrics = ragmf_res["test_metrics"] or ragmf_res["val_metrics"]
    ragmf_cal = ragmf_res["test_calibration"] or ragmf_res["val_calibration"]
    class_names = [ID_TO_CLASS[i].value for i in range(len(ID_TO_CLASS))]

    plot_confusion_matrix(
        ragmf_metrics["confusion_matrix"],
        class_names=class_names,
        title=f"RAGMF — {len(class_names)}-Class Confusion Matrix",
        output_path=figures_dir / "ragmf_confusion_matrix.png",
    )
    if ragmf_cal is not None:
        plot_calibration_curve(
            ragmf_cal,
            title="RAGMF — Reliability Calibration",
            output_path=figures_dir / "ragmf_calibration.png",
        )

    ragmf_pred_csv = (
        preds_dir / "suite_ragmf_full_test.csv"
        if (preds_dir / "suite_ragmf_full_test.csv").is_file()
        else preds_dir / "suite_ragmf_full_val.csv"
    )
    error_report: dict[str, Any] | None = None
    if ragmf_pred_csv.is_file():
        pred_df = pd.read_csv(ragmf_pred_csv)
        y_true = pred_df["target"].to_numpy()
        prob_cols = [f"prob_{c}" for c in class_names]
        y_probs = pred_df[prob_cols].to_numpy()
        plot_roc_and_pr_curves(
            y_true, y_probs, class_names=class_names, output_dir=figures_dir, prefix="ragmf"
        )
        if all(c in pred_df.columns for c in ("gate_visual", "gate_audio", "gate_sync")):
            gates = pred_df[["gate_visual", "gate_audio", "gate_sync"]].to_numpy()
            plot_ragmf_gate_weights(
                y_true, gates, class_names=class_names, output_path=figures_dir / "ragmf_gate_weights.png"
            )
        cache_index = resolved_cache / "index.csv"
        error_report = generate_error_analysis_report(
            predictions_csv=ragmf_pred_csv,
            manifest_csv=resolved_manifest,
            cache_index_csv=cache_index if cache_index.is_file() else None,
            output_dir=reports_dir,
            run_name="ragmf_full",
            max_examples=e_cfg.max_error_examples,
        )

    # 5. Intra-dataset generator-holdout generalization (when metadata permits)
    holdout_samples, gen_info = prepare_generator_holdout_splits(
        samples, holdout_generator=e_cfg.holdout_generator, seed=e_cfg.seed
    )
    if holdout_samples is not None:
        holdout_manifest = reports_dir / "generator_holdout_manifest.csv"
        save_manifest(holdout_samples, holdout_manifest)
        gen_train_res = train_fusion_model(
            project_config=project_config,
            manifest_path=holdout_manifest,
            cache_root=resolved_cache,
            visual_config=v_cfg,
            audio_config=a_cfg,
            sync_config=s_cfg,
            fusion_config=FusionModelConfig(fusion_type="ragmf"),
            training_config=t_cfg,
            run_name="generalization_generator_holdout_ragmf",
        )
        gen_info["test_metrics"] = gen_train_res["test_metrics"]
    save_generalization_report(gen_info, reports_dir / "generalization_report.json")

    summary = {
        "ablation_table": ablation["table"],
        "robustness_conditions": len(robustness["results"]) if robustness else 0,
        "generalization": gen_info,
        "error_analysis_total_errors": error_report["total_errors"] if error_report else None,
        "reports_dir": str(reports_dir),
        "figures_dir": str(figures_dir),
    }
    (reports_dir / "research_suite_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
