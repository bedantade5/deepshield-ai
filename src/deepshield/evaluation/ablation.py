"""Comparative benchmark and ablation suite across unimodal and fusion variants."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from deepshield.config import (
    AudioModelConfig,
    ExperimentConfig,
    FusionModelConfig,
    ProjectConfig,
    SyncModelConfig,
    TrainingConfig,
    VisualModelConfig,
)


def _row_from_binary(name: str, eval_scope: str, res: dict[str, Any]) -> dict[str, Any]:
    m = res["test_metrics"] or res["val_metrics"]
    return {
        "experiment": name,
        "eval_scope": eval_scope,
        "accuracy": m.get("accuracy"),
        "balanced_accuracy": m.get("balanced_accuracy"),
        "macro_precision": m.get("macro_precision"),
        "macro_recall": m.get("macro_recall"),
        "macro_f1": m.get("macro_f1"),
        "roc_auc": m.get("roc_auc"),
        "pr_auc": m.get("pr_auc"),
        "ece": None,
        "brier_score": None,
        "checkpoint_path": res.get("checkpoint_path"),
    }


def _row_from_fusion(name: str, res: dict[str, Any]) -> dict[str, Any]:
    m = res["test_metrics"] or res["val_metrics"]
    cal = res.get("test_calibration") or res.get("val_calibration") or {}
    return {
        "experiment": name,
        "eval_scope": "5class_multimodal",
        "accuracy": m.get("accuracy"),
        "balanced_accuracy": m.get("balanced_accuracy"),
        "macro_precision": m.get("macro_precision"),
        "macro_recall": m.get("macro_recall"),
        "macro_f1": m.get("macro_f1"),
        "roc_auc": m.get("roc_auc_ovr_macro"),
        "pr_auc": m.get("pr_auc_macro"),
        "ece": cal.get("ece"),
        "brier_score": cal.get("brier_score"),
        "mean_modality_weights": res.get("mean_modality_weights"),
        "checkpoint_path": res.get("checkpoint_path"),
    }


def run_ablation_and_comparison_suite(
    project_config: ProjectConfig,
    manifest_path: Path | str | None = None,
    cache_root: Path | str | None = None,
    visual_config: VisualModelConfig | None = None,
    audio_config: AudioModelConfig | None = None,
    sync_config: SyncModelConfig | None = None,
    training_config: TrainingConfig | None = None,
    experiment_config: ExperimentConfig | None = None,
) -> dict[str, Any]:
    """Run unimodal, late/concat/RAGMF fusion, and component ablation experiments."""
    from deepshield.training.train_audio import train_audio_model
    from deepshield.training.train_fusion import train_fusion_model
    from deepshield.training.train_sync import train_sync_model
    from deepshield.training.train_visual import train_visual_model

    v_cfg = visual_config or project_config.visual_model
    a_cfg = audio_config or project_config.audio_model
    s_cfg = sync_config or project_config.sync_model
    t_cfg = training_config or project_config.training
    e_cfg = experiment_config or project_config.experiment
    freeze_enc = bool(e_cfg.freeze_encoders_in_ablation)

    # 1. Independent unimodal & sync baselines on identical splits
    vis_res = train_visual_model(
        project_config=project_config,
        manifest_path=manifest_path,
        cache_root=cache_root,
        visual_config=v_cfg,
        training_config=t_cfg,
        run_name="suite_visual_only",
    )
    aud_res = train_audio_model(
        project_config=project_config,
        manifest_path=manifest_path,
        cache_root=cache_root,
        audio_config=a_cfg,
        training_config=t_cfg,
        run_name="suite_audio_only",
    )
    sync_res = train_sync_model(
        project_config=project_config,
        manifest_path=manifest_path,
        cache_root=cache_root,
        sync_config=s_cfg,
        training_config=t_cfg,
        run_name="suite_sync_branch",
    )

    vis_ckpt = vis_res["checkpoint_path"]
    aud_ckpt = aud_res["checkpoint_path"]
    sync_ckpt = sync_res["checkpoint_path"]

    # 2. Fusion baselines & ablations (warm-started from branch checkpoints)
    fusion_variants: list[tuple[str, FusionModelConfig]] = [
        (
            "late_fusion",
            FusionModelConfig(
                fusion_type="late",
                use_sync_branch=False,
                use_quality_gating=False,
                freeze_unimodal_encoders=freeze_enc,
                freeze_sync_encoder=freeze_enc,
            ),
        ),
        (
            "concat_fusion",
            FusionModelConfig(
                fusion_type="concat",
                use_sync_branch=True,
                use_quality_gating=False,
                freeze_unimodal_encoders=freeze_enc,
                freeze_sync_encoder=freeze_enc,
            ),
        ),
        (
            "ragmf_no_sync",
            FusionModelConfig(
                fusion_type="ragmf",
                use_sync_branch=False,
                use_quality_gating=True,
                freeze_unimodal_encoders=freeze_enc,
                freeze_sync_encoder=freeze_enc,
            ),
        ),
        (
            "ragmf_no_quality_gating",
            FusionModelConfig(
                fusion_type="ragmf",
                use_sync_branch=True,
                use_quality_gating=False,
                freeze_unimodal_encoders=freeze_enc,
                freeze_sync_encoder=freeze_enc,
            ),
        ),
        (
            "ragmf_full",
            FusionModelConfig(
                fusion_type="ragmf",
                use_sync_branch=True,
                use_quality_gating=True,
                freeze_unimodal_encoders=freeze_enc,
                freeze_sync_encoder=freeze_enc,
            ),
        ),
    ]

    fusion_results: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = [
        _row_from_binary("visual_only", "binary_visual", vis_res),
        _row_from_binary("audio_only", "binary_audio", aud_res),
    ]

    for exp_name, f_cfg in fusion_variants:
        res = train_fusion_model(
            project_config=project_config,
            manifest_path=manifest_path,
            cache_root=cache_root,
            visual_config=v_cfg,
            audio_config=a_cfg,
            sync_config=s_cfg,
            fusion_config=f_cfg,
            training_config=t_cfg,
            visual_checkpoint=vis_ckpt,
            audio_checkpoint=aud_ckpt,
            sync_checkpoint=sync_ckpt if f_cfg.use_sync_branch else None,
            run_name=f"suite_{exp_name}",
        )
        fusion_results[exp_name] = res
        rows.append(_row_from_fusion(exp_name, res))

    reports_dir = project_config.paths.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)
    ablation_csv = reports_dir / "ablation_table.csv"
    ablation_json = reports_dir / "ablation_summary.json"
    pd.DataFrame(rows).to_csv(ablation_csv, index=False)

    payload = {
        "seed": t_cfg.seed,
        "table": rows,
        "unimodal": {"visual_only": vis_res, "audio_only": aud_res, "sync_branch": sync_res},
        "fusion": fusion_results,
    }
    ablation_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
