"""Command-line interface for DeepShield AI dataset management."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from deepshield.config import ProjectConfig, load_config
from deepshield.data.manifest import (
    build_manifest,
    inspect_dataset_structure,
    load_manifest,
    save_manifest,
)
from deepshield.data.remote import VCapAVRemoteClient
from deepshield.data.schema import StorageMode
from deepshield.data.splitting import create_splits
from deepshield.data.verify import verify_dataset_directory, verify_manifest
from deepshield.evaluation.experiments import run_research_experiments
from deepshield.inference.analyzer import DeepShieldAnalyzer
from deepshield.inference.report import save_analysis_reports
from deepshield.preprocessing.cache import resolve_cache_root, run_preprocessing_pipeline
from deepshield.training.train_audio import train_audio_model
from deepshield.training.train_fusion import train_fusion_model
from deepshield.training.train_sync import train_sync_model
from deepshield.training.train_visual import (
    compare_visual_frame_vs_temporal,
    train_visual_model,
)
from deepshield.utils.logger import get_logger, setup_logging
from deepshield.utils.seed import set_seed

logger = get_logger(__name__)


def _apply_remote_overrides(cfg: ProjectConfig, args: argparse.Namespace) -> VCapAVRemoteClient | None:
    remote_mode = getattr(args, "remote_mode", None)
    if remote_mode:
        cfg.data = cfg.data.model_copy(
            update={"remote": cfg.data.remote.model_copy(update={"access_mode": remote_mode})}
        )
    if cfg.data.dataset_root is None:
        return VCapAVRemoteClient(cfg.data.remote)
    return None


def _write_json_report(payload: dict, output_path: Path | None) -> None:
    if output_path is None:
        return
    resolved = output_path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved report to %s", resolved)


def run_inspect(args: argparse.Namespace) -> int:
    cfg = load_config(
        data_config_path=args.config,
        dataset_root=args.dataset_root,
    )
    remote_client = _apply_remote_overrides(cfg, args)
    report = inspect_dataset_structure(
        dataset_root=cfg.data.dataset_root,
        data_config=cfg.data,
        remote_client=remote_client,
    )
    output_path = (
        Path(args.output)
        if args.output
        else cfg.paths.reports_dir / "dataset_inspection.json"
    )
    _write_json_report(report.model_dump(mode="json"), output_path)
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0 if report.exists else 1


def run_verify(args: argparse.Namespace) -> int:
    cfg = load_config(
        data_config_path=args.config,
        dataset_root=args.dataset_root,
    )
    remote_client = _apply_remote_overrides(cfg, args)
    manifest_path = Path(args.manifest) if args.manifest else None
    if manifest_path is not None:
        report = verify_manifest(
            manifest_path=manifest_path,
            dataset_root=cfg.data.dataset_root,
            data_config=cfg.data,
            remote_client=remote_client,
            check_remote_index=args.check_remote_index,
        )
    else:
        report = verify_dataset_directory(
            dataset_root=cfg.data.dataset_root,
            data_config=cfg.data,
            remote_client=remote_client,
        )

    output_path = (
        Path(args.output)
        if args.output
        else cfg.paths.reports_dir / "dataset_verification.json"
    )
    _write_json_report(report.model_dump(mode="json"), output_path)
    print(json.dumps(report.model_dump(mode="json"), indent=2))
    return 0 if report.valid else 1


def run_build_manifest(args: argparse.Namespace) -> int:
    cfg = load_config(
        data_config_path=args.config,
        dataset_root=args.dataset_root,
    )
    remote_client = _apply_remote_overrides(cfg, args)
    manifest_path = (
        Path(args.output)
        if args.output
        else cfg.paths.manifests_dir / cfg.data.default_manifest_name
    )
    _, summary = build_manifest(
        dataset_root=cfg.data.dataset_root,
        data_config=cfg.data,
        manifest_path=manifest_path,
        remote_client=remote_client,
        max_source_ids=args.max_source_ids,
    )
    summary_path = (
        Path(args.summary_output)
        if args.summary_output
        else cfg.paths.reports_dir / "manifest_summary.json"
    )
    _write_json_report(summary.model_dump(mode="json"), summary_path)
    print(json.dumps(summary.model_dump(mode="json"), indent=2))
    return 0 if summary.included_samples > 0 else 1


def run_create_splits(args: argparse.Namespace) -> int:
    cfg = load_config(data_config_path=args.config)
    split_cfg = cfg.data.splitting.model_copy()
    if args.seed is not None:
        split_cfg = split_cfg.model_copy(update={"seed": args.seed})
    if args.strict_groups:
        split_cfg = split_cfg.model_copy(update={"allow_fallback_grouping": False})

    set_seed(split_cfg.seed)

    input_manifest = (
        Path(args.manifest)
        if args.manifest
        else cfg.paths.manifests_dir / cfg.data.default_manifest_name
    )
    output_manifest = (
        Path(args.output)
        if args.output
        else cfg.paths.manifests_dir / cfg.data.default_split_manifest_name
    )

    samples = load_manifest(input_manifest)
    split_samples, audit = create_splits(samples, config=split_cfg)
    save_manifest(split_samples, output_manifest)

    audit_path = (
        Path(args.audit_output)
        if args.audit_output
        else cfg.paths.reports_dir / "split_audit.json"
    )
    _write_json_report(audit.model_dump(mode="json"), audit_path)
    print(json.dumps(audit.model_dump(mode="json"), indent=2))
    return 0 if audit.leakage_free else 1


def run_preprocess(args: argparse.Namespace) -> int:
    cfg = load_config(
        data_config_path=args.data_config,
        preprocessing_config_path=args.config,
        dataset_root=args.dataset_root,
    )
    remote_client = _apply_remote_overrides(cfg, args)
    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else cfg.paths.manifests_dir / cfg.data.default_split_manifest_name
    )
    samples = load_manifest(manifest_path)

    if args.split:
        samples = [
            s for s in samples if s.split is not None and s.split.value == args.split
        ]

    if remote_client is None and any(s.storage_mode == StorageMode.REMOTE_HF_ZIP for s in samples):
        remote_client = VCapAVRemoteClient(cfg.data.remote)

    cache_root = resolve_cache_root(
        project_config=cfg,
        processed_dir=args.output_dir,
    )
    summary = run_preprocessing_pipeline(
        samples=samples,
        dataset_root=cfg.data.dataset_root,
        cache_root=cache_root,
        config=cfg.preprocessing,
        remote_client=remote_client,
        overwrite=args.overwrite,
        limit=args.limit,
        max_workers=args.num_workers,
    )
    report_path = (
        Path(args.summary_output)
        if args.summary_output
        else cfg.paths.reports_dir / "preprocessing_summary.json"
    )
    _write_json_report(summary, report_path)
    print(json.dumps(summary, indent=2))
    return 0 if summary["requested_samples"] == 0 or summary["processed_new"] + summary["reused_cached"] > 0 else 1


def _apply_artifacts_override(cfg: ProjectConfig, args: argparse.Namespace) -> None:
    artifacts_dir = getattr(args, "artifacts_dir", None)
    if artifacts_dir:
        root = Path(artifacts_dir).expanduser().resolve()
        cfg.paths = cfg.paths.model_copy(
            update={
                "artifacts_dir": root,
                "checkpoints_dir": root / "checkpoints",
                "logs_dir": root / "logs",
                "predictions_dir": root / "predictions",
                "figures_dir": root / "figures",
                "reports_dir": root / "reports",
            }
        )


def _apply_training_overrides(cfg: ProjectConfig, args: argparse.Namespace) -> None:
    _apply_artifacts_override(cfg, args)
    updates: dict = {}
    if args.epochs is not None:
        updates["epochs"] = args.epochs
    if args.batch_size is not None:
        updates["batch_size"] = args.batch_size
    if args.lr is not None:
        updates["learning_rate"] = args.lr
    if args.device is not None:
        updates["device"] = args.device
    if updates:
        cfg.training = cfg.training.model_copy(update=updates)


def run_train_visual(args: argparse.Namespace) -> int:
    default_model_cfg = (
        "configs/models/visual_cnn.yaml"
        if args.variant == "frame_cnn"
        else "configs/models/visual_gru.yaml"
    )
    cfg = load_config(
        data_config_path=args.data_config,
        preprocessing_config_path=args.preproc_config,
        visual_model_config_path=args.model_config or default_model_cfg,
        training_config_path=args.training_config or "configs/training/visual.yaml",
    )
    _apply_training_overrides(cfg, args)
    v_updates: dict = {}
    if args.backbone is not None:
        v_updates["backbone"] = args.backbone
    if args.no_pretrained:
        v_updates["pretrained"] = False
    if args.variant in ("frame_cnn", "cnn_gru"):
        v_updates["variant"] = args.variant
    if v_updates:
        cfg.visual_model = cfg.visual_model.model_copy(update=v_updates)

    if args.variant == "compare":
        result = compare_visual_frame_vs_temporal(
            project_config=cfg,
            manifest_path=args.manifest,
            cache_root=args.cache_dir,
        )
    else:
        result = train_visual_model(
            project_config=cfg,
            manifest_path=args.manifest,
            cache_root=args.cache_dir,
            run_name=args.run_name,
        )
    print(json.dumps(result, indent=2))
    return 0


def run_train_audio(args: argparse.Namespace) -> int:
    default_model_cfg = (
        "configs/models/audio_wav2vec2.yaml"
        if args.variant == "wav2vec2"
        else "configs/models/audio_cnn.yaml"
    )
    cfg = load_config(
        data_config_path=args.data_config,
        preprocessing_config_path=args.preproc_config,
        audio_model_config_path=args.model_config or default_model_cfg,
        training_config_path=args.training_config or "configs/training/audio.yaml",
        dataset_root=args.dataset_root,
    )
    _apply_training_overrides(cfg, args)
    a_updates: dict = {}
    if args.variant is not None:
        a_updates["variant"] = args.variant
    if args.no_pretrained:
        a_updates["wav2vec2_pretrained"] = False
    if a_updates:
        cfg.audio_model = cfg.audio_model.model_copy(update=a_updates)

    result = train_audio_model(
        project_config=cfg,
        manifest_path=args.manifest,
        cache_root=args.cache_dir,
        run_name=args.run_name,
    )
    print(json.dumps(result, indent=2))
    return 0


def run_train_sync(args: argparse.Namespace) -> int:
    cfg = load_config(
        data_config_path=args.data_config,
        preprocessing_config_path=args.preproc_config,
        sync_model_config_path=args.model_config or "configs/models/sync_encoder.yaml",
        training_config_path=args.training_config or "configs/training/sync.yaml",
    )
    _apply_training_overrides(cfg, args)
    result = train_sync_model(
        project_config=cfg,
        manifest_path=args.manifest,
        cache_root=args.cache_dir,
        only_bonafide_clips=not args.all_classes,
        run_name=args.run_name or "sync_encoder",
    )
    print(json.dumps(result, indent=2))
    return 0


def run_train_fusion(args: argparse.Namespace) -> int:
    default_fusion_cfg = f"configs/models/fusion_{args.fusion_type}.yaml"
    cfg = load_config(
        data_config_path=args.data_config,
        preprocessing_config_path=args.preproc_config,
        fusion_model_config_path=args.model_config or default_fusion_cfg,
        training_config_path=args.training_config or "configs/training/fusion.yaml",
    )
    _apply_training_overrides(cfg, args)
    f_updates: dict = {"fusion_type": args.fusion_type}
    if args.no_sync:
        f_updates["use_sync_branch"] = False
    if args.no_quality_gating:
        f_updates["use_quality_gating"] = False
    if getattr(args, "freeze_encoders", False):
        f_updates["freeze_unimodal_encoders"] = True
        f_updates["freeze_sync_encoder"] = True
    cfg.fusion_model = cfg.fusion_model.model_copy(update=f_updates)
    if args.no_pretrained:
        cfg.visual_model = cfg.visual_model.model_copy(update={"pretrained": False})

    result = train_fusion_model(
        project_config=cfg,
        manifest_path=args.manifest,
        cache_root=args.cache_dir,
        visual_checkpoint=args.visual_checkpoint,
        audio_checkpoint=args.audio_checkpoint,
        sync_checkpoint=args.sync_checkpoint,
        run_name=args.run_name,
    )
    print(json.dumps(result, indent=2))
    return 0


def run_experiments_cmd(args: argparse.Namespace) -> int:
    cfg = load_config(
        data_config_path=args.data_config,
        preprocessing_config_path=args.preproc_config,
        training_config_path=args.training_config or "configs/training/fusion.yaml",
        experiment_config_path=args.experiment_config or "configs/experiments/research_suite.yaml",
    )
    _apply_training_overrides(cfg, args)
    if args.no_pretrained:
        cfg.visual_model = cfg.visual_model.model_copy(update={"pretrained": False})
    if args.backbone:
        cfg.visual_model = cfg.visual_model.model_copy(update={"backbone": args.backbone})
    if getattr(args, "freeze_encoders", False):
        cfg.experiment = cfg.experiment.model_copy(update={"freeze_encoders_in_ablation": True})

    result = run_research_experiments(
        project_config=cfg,
        manifest_path=args.manifest,
        cache_root=args.cache_dir,
    )
    print(json.dumps(result, indent=2))
    return 0


def run_analyze(args: argparse.Namespace) -> int:
    cfg = load_config(
        data_config_path=args.data_config,
        preprocessing_config_path=args.preproc_config,
    )
    if args.fusion_checkpoint:
        analyzer = DeepShieldAnalyzer(
            project_config=cfg,
            fusion_checkpoint=args.fusion_checkpoint,
            device=args.device or "auto",
        )
    elif args.visual_checkpoint and args.audio_checkpoint:
        analyzer = DeepShieldAnalyzer(
            project_config=cfg,
            visual_checkpoint=args.visual_checkpoint,
            audio_checkpoint=args.audio_checkpoint,
            sync_checkpoint=args.sync_checkpoint,
            device=args.device or "auto",
        )
    else:
        analyzer = DeepShieldAnalyzer.from_checkpoints_dir(
            project_config=cfg,
            device=args.device or "auto",
        )

    result, artifacts = analyzer.analyze(
        args.video,
        compute_gradcam=not args.no_gradcam,
        compute_windows=not args.no_windows,
    )
    out_dir = Path(args.output_dir) if args.output_dir else cfg.paths.reports_dir
    saved = save_analysis_reports(result, artifacts, output_dir=out_dir)
    payload = result.model_dump(mode="json")
    payload["saved_reports"] = {k: str(v) for k, v in saved.items()}
    print(json.dumps(payload, indent=2))
    return 0


def run_serve_api(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "deepshield.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level `deepshield` argument parser."""
    parser = argparse.ArgumentParser(
        prog="deepshield",
        description=(
            "DeepShield AI: A Multimodal Deepfake Detection System for "
            "AI-Generated Environmental Audio and Video (VCapAV)."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging verbosity (DEBUG, INFO, WARNING, ERROR).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # inspect
    p_inspect = subparsers.add_parser(
        "inspect", help="Inspect remote Hugging Face VCapAV archives or local dataset directory."
    )
    p_inspect.add_argument("--dataset-root", default=None, help="Optional local VCapAV root (omit for remote HF).")
    p_inspect.add_argument("--config", default=None, help="Path to data YAML config.")
    p_inspect.add_argument("--output", default=None, help="JSON report output path.")
    p_inspect.add_argument(
        "--remote-mode",
        choices=["remote_stream", "selective_download", "auto"],
        default=None,
        help="Override VCapAV remote access mode.",
    )
    p_inspect.set_defaults(func=run_inspect)

    # verify
    p_verify = subparsers.add_parser(
        "verify", help="Verify VCapAV source archives or generated manifest integrity."
    )
    p_verify.add_argument("--dataset-root", default=None, help="Optional local VCapAV root (omit for remote HF).")
    p_verify.add_argument("--manifest", default=None, help="Manifest CSV/JSONL path to verify.")
    p_verify.add_argument("--config", default=None, help="Path to data YAML config.")
    p_verify.add_argument("--output", default=None, help="JSON report output path.")
    p_verify.add_argument(
        "--check-remote-index",
        action="store_true",
        help="Cross-check remote manifest entries against Hugging Face ZIP central directories.",
    )
    p_verify.add_argument(
        "--remote-mode",
        choices=["remote_stream", "selective_download", "auto"],
        default=None,
        help="Override VCapAV remote access mode.",
    )
    p_verify.set_defaults(func=run_verify)

    # build-manifest
    p_manifest = subparsers.add_parser(
        "build-manifest", help="Build standardized VCapAV manifest CSV/JSONL from remote HF or local files."
    )
    p_manifest.add_argument("--dataset-root", default=None, help="Optional local VCapAV root (omit for remote HF).")
    p_manifest.add_argument("--config", default=None, help="Path to data YAML config.")
    p_manifest.add_argument("--output", default=None, help="Output manifest path (.csv or .jsonl).")
    p_manifest.add_argument("--summary-output", default=None, help="JSON summary output path.")
    p_manifest.add_argument(
        "--max-source-ids",
        type=int,
        default=None,
        help="Limit manifest generation to the first N aligned VGGSound source IDs.",
    )
    p_manifest.add_argument(
        "--remote-mode",
        choices=["remote_stream", "selective_download", "auto"],
        default=None,
        help="Override VCapAV remote access mode.",
    )
    p_manifest.set_defaults(func=run_build_manifest)

    # create-splits
    p_splits = subparsers.add_parser(
        "create-splits", help="Create leakage-aware train/val/test splits from a manifest."
    )
    p_splits.add_argument("--manifest", default=None, help="Input manifest path.")
    p_splits.add_argument("--output", default=None, help="Output split manifest path.")
    p_splits.add_argument("--config", default=None, help="Path to data YAML config.")
    p_splits.add_argument("--audit-output", default=None, help="Split audit JSON path.")
    p_splits.add_argument("--seed", type=int, default=None, help="Random seed override.")
    p_splits.add_argument(
        "--strict-groups",
        action="store_true",
        help="Fail if any sample lacks source_id/video_source_id.",
    )
    p_splits.set_defaults(func=run_create_splits)

    # preprocess
    p_pre = subparsers.add_parser(
        "preprocess", help="Fetch (via bounded cache), extract, align, and cache VCapAV features."
    )
    p_pre.add_argument("--dataset-root", default=None, help="Optional local VCapAV root (omit for remote HF).")
    p_pre.add_argument("--manifest", default=None, help="Input split manifest CSV/JSONL.")
    p_pre.add_argument("--data-config", default=None, help="Path to data YAML config.")
    p_pre.add_argument("--config", default=None, help="Path to preprocessing YAML config.")
    p_pre.add_argument("--output-dir", default=None, help="Base processed cache directory.")
    p_pre.add_argument("--summary-output", default=None, help="JSON summary output path.")
    p_pre.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default=None,
        help="Optional split filter.",
    )
    p_pre.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N matching samples (recommended for subset validation).",
    )
    p_pre.add_argument(
        "--remote-mode",
        choices=["remote_stream", "selective_download", "auto"],
        default=None,
        help="Override VCapAV remote access mode.",
    )
    p_pre.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute even when cached .npz outputs already exist.",
    )
    p_pre.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Optional worker threads for concurrent remote/local preprocessing.",
    )
    p_pre.set_defaults(func=run_preprocess)

    # train-visual
    p_tv = subparsers.add_parser(
        "train-visual", help="Train and evaluate frame CNN or CNN+GRU visual detector."
    )
    p_tv.add_argument("--manifest", default=None, help="Split manifest CSV/JSONL.")
    p_tv.add_argument("--cache-dir", default=None, help="Processed cache fingerprint directory.")
    p_tv.add_argument("--data-config", default=None, help="Data YAML config path.")
    p_tv.add_argument("--preproc-config", default=None, help="Preprocessing YAML config path.")
    p_tv.add_argument("--model-config", default=None, help="Visual model YAML config path.")
    p_tv.add_argument("--training-config", default=None, help="Training YAML config path.")
    p_tv.add_argument(
        "--variant",
        choices=["frame_cnn", "cnn_gru", "compare"],
        default="cnn_gru",
        help="Model variant or side-by-side comparison.",
    )
    p_tv.add_argument("--backbone", default=None, help="Override CNN backbone name.")
    p_tv.add_argument("--no-pretrained", action="store_true", help="Disable pretrained weights.")
    p_tv.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    p_tv.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    p_tv.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    p_tv.add_argument("--device", default=None, help="Compute device (auto, cpu, cuda).")
    p_tv.add_argument("--run-name", default=None, help="Optional run name prefix.")
    p_tv.add_argument("--artifacts-dir", default=None, help="Separate artifacts output directory.")
    p_tv.set_defaults(func=run_train_visual)

    # train-audio
    p_ta = subparsers.add_parser(
        "train-audio", help="Train and evaluate Log-Mel CNN or Wav2Vec2 audio detector."
    )
    p_ta.add_argument("--dataset-root", default=None, help="Optional local root for raw waveform loading (remote HF used otherwise).")
    p_ta.add_argument("--manifest", default=None, help="Split manifest CSV/JSONL.")
    p_ta.add_argument("--cache-dir", default=None, help="Processed cache fingerprint directory.")
    p_ta.add_argument("--data-config", default=None, help="Data YAML config path.")
    p_ta.add_argument("--preproc-config", default=None, help="Preprocessing YAML config path.")
    p_ta.add_argument("--model-config", default=None, help="Audio model YAML config path.")
    p_ta.add_argument("--training-config", default=None, help="Training YAML config path.")
    p_ta.add_argument(
        "--variant",
        choices=["audio_cnn", "wav2vec2"],
        default="audio_cnn",
        help="Audio model variant.",
    )
    p_ta.add_argument("--no-pretrained", action="store_true", help="Disable pretrained weights.")
    p_ta.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    p_ta.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    p_ta.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    p_ta.add_argument("--device", default=None, help="Compute device (auto, cpu, cuda).")
    p_ta.add_argument("--run-name", default=None, help="Optional run name prefix.")
    p_ta.add_argument("--artifacts-dir", default=None, help="Separate artifacts output directory.")
    p_ta.set_defaults(func=run_train_audio)

    # train-sync
    p_ts = subparsers.add_parser(
        "train-sync", help="Train and evaluate audio-visual synchronization model."
    )
    p_ts.add_argument("--manifest", default=None, help="Split manifest CSV/JSONL.")
    p_ts.add_argument("--cache-dir", default=None, help="Processed cache fingerprint directory.")
    p_ts.add_argument("--data-config", default=None, help="Data YAML config path.")
    p_ts.add_argument("--preproc-config", default=None, help="Preprocessing YAML config path.")
    p_ts.add_argument("--model-config", default=None, help="Sync model YAML config path.")
    p_ts.add_argument("--training-config", default=None, help="Training YAML config path.")
    p_ts.add_argument("--all-classes", action="store_true", help="Train on all classes instead of BONAFIDE only.")
    p_ts.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    p_ts.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    p_ts.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    p_ts.add_argument("--device", default=None, help="Compute device (auto, cpu, cuda).")
    p_ts.add_argument("--run-name", default=None, help="Optional run name prefix.")
    p_ts.add_argument("--artifacts-dir", default=None, help="Separate artifacts output directory.")
    p_ts.set_defaults(func=run_train_sync)

    # train-fusion
    p_tf = subparsers.add_parser(
        "train-fusion", help="Train and evaluate VCapAV multimodal fusion model."
    )
    p_tf.add_argument("--manifest", default=None, help="Split manifest CSV/JSONL.")
    p_tf.add_argument("--cache-dir", default=None, help="Processed cache fingerprint directory.")
    p_tf.add_argument("--data-config", default=None, help="Data YAML config path.")
    p_tf.add_argument("--preproc-config", default=None, help="Preprocessing YAML config path.")
    p_tf.add_argument("--model-config", default=None, help="Fusion model YAML config path.")
    p_tf.add_argument("--training-config", default=None, help="Training YAML config path.")
    p_tf.add_argument("--fusion-type", choices=["late", "concat", "ragmf"], default="ragmf")
    p_tf.add_argument("--visual-checkpoint", default=None, help="Optional pretrained visual checkpoint.")
    p_tf.add_argument("--audio-checkpoint", default=None, help="Optional pretrained audio checkpoint.")
    p_tf.add_argument("--sync-checkpoint", default=None, help="Optional pretrained sync checkpoint.")
    p_tf.add_argument("--no-sync", action="store_true", help="Disable sync branch (ablation).")
    p_tf.add_argument("--no-quality-gating", action="store_true", help="Disable quality gating (ablation).")
    p_tf.add_argument("--freeze-encoders", action="store_true", help="Freeze unimodal/sync encoders during fusion.")
    p_tf.add_argument("--no-pretrained", action="store_true", help="Disable pretrained visual weights.")
    p_tf.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    p_tf.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    p_tf.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    p_tf.add_argument("--device", default=None, help="Compute device (auto, cpu, cuda).")
    p_tf.add_argument("--run-name", default=None, help="Optional run name prefix.")
    p_tf.add_argument("--artifacts-dir", default=None, help="Separate artifacts output directory.")
    p_tf.set_defaults(func=run_train_fusion)

    # run-experiments
    p_exp = subparsers.add_parser(
        "run-experiments", help="Run full comparative, ablation, robustness, and plot suite."
    )
    p_exp.add_argument("--manifest", default=None, help="Split manifest CSV/JSONL.")
    p_exp.add_argument("--cache-dir", default=None, help="Processed cache fingerprint directory.")
    p_exp.add_argument("--data-config", default=None, help="Data YAML config path.")
    p_exp.add_argument("--preproc-config", default=None, help="Preprocessing YAML config path.")
    p_exp.add_argument("--training-config", default=None, help="Training YAML config path.")
    p_exp.add_argument("--experiment-config", default=None, help="Experiment suite YAML config path.")
    p_exp.add_argument("--backbone", default=None, help="Override visual backbone.")
    p_exp.add_argument("--no-pretrained", action="store_true", help="Disable pretrained visual weights.")
    p_exp.add_argument("--freeze-encoders", action="store_true", help="Freeze unimodal/sync encoders in fusion ablations.")
    p_exp.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    p_exp.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    p_exp.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    p_exp.add_argument("--device", default=None, help="Compute device (auto, cpu, cuda).")
    p_exp.add_argument("--artifacts-dir", default=None, help="Separate artifacts output directory.")
    p_exp.set_defaults(func=run_experiments_cmd)

    # analyze
    p_an = subparsers.add_parser(
        "analyze", help="Analyze a video file using trained DeepShield checkpoints."
    )
    p_an.add_argument("video", help="Path to input video file.")
    p_an.add_argument("--fusion-checkpoint", default=None, help="Trained fusion .pt checkpoint.")
    p_an.add_argument("--visual-checkpoint", default=None, help="Trained visual .pt checkpoint.")
    p_an.add_argument("--audio-checkpoint", default=None, help="Trained audio .pt checkpoint.")
    p_an.add_argument("--sync-checkpoint", default=None, help="Optional trained sync .pt checkpoint.")
    p_an.add_argument("--data-config", default=None, help="Data YAML config path.")
    p_an.add_argument("--preproc-config", default=None, help="Preprocessing YAML config path.")
    p_an.add_argument("--output-dir", default=None, help="Directory for JSON/MD/HTML reports.")
    p_an.add_argument("--device", default=None, help="Compute device (auto, cpu, cuda).")
    p_an.add_argument("--no-gradcam", action="store_true", help="Skip Grad-CAM overlays.")
    p_an.add_argument("--no-windows", action="store_true", help="Skip exploratory window scores.")
    p_an.set_defaults(func=run_analyze)

    # serve-api
    p_api = subparsers.add_parser(
        "serve-api", help="Launch FastAPI backend for the DeepShield AI Next.js web app."
    )
    p_api.add_argument("--host", default="127.0.0.1", help="Bind host.")
    p_api.add_argument("--port", type=int, default=8000, help="Bind port.")
    p_api.add_argument("--reload", action="store_true", help="Enable auto-reload.")
    p_api.set_defaults(func=run_serve_api)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(level=args.log_level)
    try:
        return int(args.func(args))
    except Exception as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
