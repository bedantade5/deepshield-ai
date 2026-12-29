"""Configuration schemas and YAML/environment loaders for DeepShield AI (VCapAV)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root by walking upward for `pyproject.toml`."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return current


def _resolve_path(value: Path | str, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


class PathsConfig(BaseModel):
    """Workspace directory paths, resolved relative to project root."""

    project_root: Path = Field(default_factory=find_project_root)
    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    cache_dir: Path = Path("data/cache")
    interim_dir: Path = Path("data/interim")
    processed_dir: Path = Path("data/processed")
    manifests_dir: Path = Path("data/manifests")
    artifacts_dir: Path = Path("artifacts")
    checkpoints_dir: Path = Path("artifacts/checkpoints")
    logs_dir: Path = Path("artifacts/logs")
    predictions_dir: Path = Path("artifacts/predictions")
    figures_dir: Path = Path("artifacts/figures")
    reports_dir: Path = Path("artifacts/reports")

    @model_validator(mode="after")
    def _resolve_all_paths(self) -> PathsConfig:
        root = self.project_root.expanduser().resolve()
        self.project_root = root
        for field_name in (
            "data_dir",
            "raw_dir",
            "cache_dir",
            "interim_dir",
            "processed_dir",
            "manifests_dir",
            "artifacts_dir",
            "checkpoints_dir",
            "logs_dir",
            "predictions_dir",
            "figures_dir",
            "reports_dir",
        ):
            setattr(self, field_name, _resolve_path(getattr(self, field_name), root))
        return self


class SplittingConfig(BaseModel):
    """Leakage-aware dataset splitting configuration."""

    train_ratio: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.15, gt=0.0, lt=1.0)
    seed: int = Field(default=42, ge=0)
    stratify_by: str = Field(default="label")
    group_priority: list[str] = Field(
        default_factory=lambda: [
            "video_source_id",
            "source_id",
            "filename_stem",
            "sample_id",
        ]
    )
    allow_fallback_grouping: bool = True

    @model_validator(mode="after")
    def _validate_ratios(self) -> SplittingConfig:
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0 (got {total:.6f}: "
                f"train={self.train_ratio}, val={self.val_ratio}, test={self.test_ratio})."
            )
        return self


class VCapAVArchiveSpec(BaseModel):
    """Specification of a single archive inside the VCapAV repository."""

    archive_path: str
    modality: str  # "video" or "audio"
    category: str  # VCapAVCategory value
    generator: str
    paradigm: str  # "real", "T2A", "V2A", "T2V"
    stem_suffix: str = ""


class RemoteVCapAVConfig(BaseModel):
    """Remote Hugging Face Hub access and bounded local cache settings for VCapAV."""

    repo_id: str = "WailyWang/VCapAV"
    revision: str = "main"
    zenodo_record_url: str = "https://zenodo.org/records/15498946"
    access_mode: str = "remote_stream"  # "remote_stream", "selective_download", "auto", "local"
    cache_dir: Path = Path("data/cache/vcapav")
    max_cache_gb: float = Field(default=5.0, gt=0.0)
    max_cached_files: int | None = Field(default=None, gt=0)
    max_retries: int = Field(default=4, ge=1)
    retry_backoff_sec: float = Field(default=1.5, gt=0.0)
    request_timeout_sec: float = Field(default=60.0, gt=0.0)
    token_env_var: str = "HF_TOKEN"
    archives: dict[str, VCapAVArchiveSpec] = Field(default_factory=dict)


class DataConfig(BaseModel):
    """VCapAV dataset discovery, remote pairing, and manifest settings."""

    dataset_name: str = "VCapAV"
    dataset_root: Path | None = None
    video_extensions: list[str] = Field(
        default_factory=lambda: [".mp4", ".avi", ".mov", ".mkv", ".webm"]
    )
    audio_extensions: list[str] = Field(
        default_factory=lambda: [".wav", ".flac", ".mp3", ".m4a"]
    )
    default_manifest_name: str = "vcapav_manifest.csv"
    default_split_manifest_name: str = "vcapav_splits.csv"
    include_kling_t2v: bool = True
    prioritize_all_kling: bool = False
    max_source_ids: int | None = Field(default=None, gt=0)
    category_aliases: dict[str, str] = Field(default_factory=dict)
    ignore_directories: list[str] = Field(
        default_factory=lambda: [".git", "__pycache__", ".ipynb_checkpoints"]
    )
    remote: RemoteVCapAVConfig = Field(default_factory=RemoteVCapAVConfig)
    splitting: SplittingConfig = Field(default_factory=SplittingConfig)

    @field_validator("video_extensions", "audio_extensions")
    @classmethod
    def _normalize_extensions(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        for ext in value:
            cleaned = ext.strip().lower()
            if not cleaned:
                continue
            if not cleaned.startswith("."):
                cleaned = f".{cleaned}"
            normalized.append(cleaned)
        return normalized

    @field_validator("dataset_root", mode="before")
    @classmethod
    def _empty_root_to_none(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return Path(str(value)).expanduser()


class VideoPreprocessingConfig(BaseModel):
    """Environmental visual scene preprocessing configuration."""

    target_fps: float = Field(default=4.0, gt=0.0)
    max_frames_per_video: int = Field(default=40, gt=0)
    frame_size: tuple[int, int] = (224, 224)
    resize_mode: str = "letterbox"  # "letterbox", "resize", "center_crop"
    compute_motion_features: bool = True


class AudioPreprocessingConfig(BaseModel):
    """Environmental audio extraction and Log-Mel spectrogram configuration."""

    sample_rate: int = Field(default=16000, gt=0)
    mono: bool = True
    max_duration_sec: float = Field(default=10.0, gt=0.0)
    n_mels: int = Field(default=80, gt=0)
    n_fft: int = Field(default=1024, gt=0)
    hop_length: int = Field(default=256, gt=0)
    win_length: int = Field(default=1024, gt=0)
    f_min: float = Field(default=20.0, ge=0.0)
    f_max: float = Field(default=8000.0, gt=0.0)
    normalize_audio: bool = True
    top_db: float = Field(default=80.0, gt=0.0)
    backend: str = "auto"
    ffmpeg_path: str | None = None


class SynchronizationConfig(BaseModel):
    """Audio-visual scene-correspondence windowing settings."""

    window_sec: float = Field(default=1.0, gt=0.0)
    stride_sec: float = Field(default=0.5, gt=0.0)
    min_window_coverage: float = Field(default=0.5, gt=0.0, le=1.0)
    max_windows: int = Field(default=18, gt=0)


class PreprocessingConfig(BaseModel):
    """Combined preprocessing configuration."""

    video: VideoPreprocessingConfig = Field(default_factory=VideoPreprocessingConfig)
    audio: AudioPreprocessingConfig = Field(default_factory=AudioPreprocessingConfig)
    synchronization: SynchronizationConfig = Field(default_factory=SynchronizationConfig)
    cache_dir: Path | None = None
    cache_format: str = "npz"
    skip_existing: bool = True
    num_workers: int = Field(default=4, ge=0)


class VisualModelConfig(BaseModel):
    """Visual scene deepfake detector architecture configuration."""

    variant: str = "cnn_gru"  # "frame_cnn" or "cnn_gru"
    backbone: str = "xception"
    pretrained: bool = True
    embedding_dim: int = Field(default=512, gt=0)
    freeze_backbone: bool = False
    dropout: float = Field(default=0.3, ge=0.0, lt=1.0)
    gru_hidden_size: int = Field(default=256, gt=0)
    gru_num_layers: int = Field(default=2, gt=0)
    gru_bidirectional: bool = True
    temporal_pooling: str = "attention"
    frame_chunk_size: int = Field(default=16, gt=0)


class AudioModelConfig(BaseModel):
    """Environmental audio deepfake detector architecture configuration."""

    variant: str = "audio_cnn"  # "audio_cnn" or "wav2vec2"
    n_mels: int = Field(default=80, gt=0)
    base_channels: int = Field(default=32, gt=0)
    embedding_dim: int = Field(default=256, gt=0)
    dropout: float = Field(default=0.3, ge=0.0, lt=1.0)
    wav2vec2_model_name: str = "facebook/wav2vec2-base"
    wav2vec2_pretrained: bool = True
    freeze_feature_extractor: bool = True


class SyncModelConfig(BaseModel):
    """Audio-visual scene-correspondence encoder configuration."""

    n_mels: int = Field(default=80, gt=0)
    embedding_dim: int = Field(default=128, gt=0)
    hidden_dim: int = Field(default=128, gt=0)
    dropout: float = Field(default=0.2, ge=0.0, lt=1.0)
    shift_min_frames: int = Field(default=15, gt=0)
    shift_max_frames: int = Field(default=90, gt=0)
    contrastive_margin: float = Field(default=0.3, ge=0.0, le=2.0)


class FusionModelConfig(BaseModel):
    """Multimodal fusion architecture configuration (`late`, `concat`, `ragmf`)."""

    fusion_type: str = "ragmf"
    num_classes: int = Field(default=5, ge=2)
    fusion_dim: int = Field(default=256, gt=0)
    hidden_dim: int = Field(default=256, gt=0)
    quality_dim: int = Field(default=8, gt=0)
    dropout: float = Field(default=0.3, ge=0.0, lt=1.0)
    use_visual_branch: bool = True
    use_audio_branch: bool = True
    use_sync_branch: bool = True
    use_quality_gating: bool = True
    aux_loss_weight: float = Field(default=0.3, ge=0.0)
    freeze_unimodal_encoders: bool = False
    freeze_sync_encoder: bool = False


class TrainingConfig(BaseModel):
    """Reusable training loop configuration."""

    epochs: int = Field(default=20, gt=0)
    batch_size: int = Field(default=8, gt=0)
    num_workers: int = Field(default=0, ge=0)
    learning_rate: float = Field(default=3e-4, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    scheduler_step_size: int = Field(default=5, gt=0)
    scheduler_gamma: float = Field(default=0.5, gt=0.0, lt=1.0)
    min_lr: float = Field(default=1e-6, ge=0.0)
    early_stopping_patience: int = Field(default=5, gt=0)
    early_stopping_min_delta: float = Field(default=1e-4, ge=0.0)
    monitor_metric: str = "val_macro_f1"
    monitor_mode: str = "max"
    use_class_weights: bool = True
    pos_weight_cap: float = Field(default=10.0, gt=0.0)
    label_smoothing: float = Field(default=0.0, ge=0.0, lt=0.5)
    grad_clip_norm: float | None = Field(default=1.0, gt=0.0)
    use_amp: bool = False
    device: str = "auto"
    seed: int = Field(default=42, ge=0)
    decision_threshold: float = Field(default=0.5, gt=0.0, lt=1.0)


class ExperimentConfig(BaseModel):
    """Research experiment suite configuration."""

    seed: int = Field(default=42, ge=0)
    jpeg_qualities: list[int] = Field(default_factory=lambda: [75, 50, 25])
    resolution_scales: list[float] = Field(default_factory=lambda: [0.75, 0.5, 0.25])
    audio_snr_dbs: list[float] = Field(default_factory=lambda: [20.0, 10.0, 0.0])
    desync_shifts_sec: list[float] = Field(default_factory=lambda: [0.25, 0.5, 1.0])
    calibration_bins: int = Field(default=10, ge=2)
    holdout_generator: str | None = None
    freeze_encoders_in_ablation: bool = False
    max_error_examples: int = Field(default=25, gt=0)


class ProjectConfig(BaseModel):
    """Top-level configuration bundle for DeepShield AI."""

    seed: int = Field(default=42, ge=0)
    log_level: str = "INFO"
    paths: PathsConfig = Field(default_factory=PathsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    visual_model: VisualModelConfig = Field(default_factory=VisualModelConfig)
    audio_model: AudioModelConfig = Field(default_factory=AudioModelConfig)
    sync_model: SyncModelConfig = Field(default_factory=SyncModelConfig)
    fusion_model: FusionModelConfig = Field(default_factory=FusionModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)


def load_yaml_file(path: Path | str) -> dict[str, Any]:
    """Load a YAML mapping safely from disk."""
    yaml_path = Path(path).expanduser().resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {yaml_path}")
    with yaml_path.open("r", encoding="utf-8") as handle:
        content = yaml.safe_load(handle)
    if content is None:
        return {}
    if not isinstance(content, dict):
        raise ValueError(f"Expected YAML mapping in {yaml_path}, got {type(content).__name__}.")
    return content


def load_config(
    data_config_path: Path | str | None = None,
    preprocessing_config_path: Path | str | None = None,
    visual_model_config_path: Path | str | None = None,
    audio_model_config_path: Path | str | None = None,
    sync_model_config_path: Path | str | None = None,
    fusion_model_config_path: Path | str | None = None,
    training_config_path: Path | str | None = None,
    experiment_config_path: Path | str | None = None,
    dataset_root: Path | str | None = None,
    project_root: Path | str | None = None,
    env_file: Path | str | None = None,
) -> ProjectConfig:
    """Load project configuration from YAML files and environment variables."""
    resolved_root = (
        Path(project_root).expanduser().resolve()
        if project_root is not None
        else find_project_root()
    )

    dotenv_path = Path(env_file) if env_file is not None else resolved_root / ".env"
    if dotenv_path.is_file():
        load_dotenv(dotenv_path=dotenv_path, override=False)

    config_dir = Path(
        os.environ.get("DEEPSHIELD_CONFIG_DIR", resolved_root / "configs")
    )
    if not config_dir.is_absolute():
        config_dir = (resolved_root / config_dir).resolve()

    data_yaml_path = (
        _resolve_path(data_config_path, resolved_root)
        if data_config_path is not None
        else config_dir / "data" / "vcapav.yaml"
    )
    preproc_yaml_path = (
        _resolve_path(preprocessing_config_path, resolved_root)
        if preprocessing_config_path is not None
        else config_dir / "preprocessing" / "default.yaml"
    )

    data_dict = load_yaml_file(data_yaml_path) if data_yaml_path.is_file() else {}
    preproc_dict = load_yaml_file(preproc_yaml_path) if preproc_yaml_path.is_file() else {}

    visual_yaml_path = (
        _resolve_path(visual_model_config_path, resolved_root)
        if visual_model_config_path is not None
        else config_dir / "models" / "visual_gru.yaml"
    )
    audio_yaml_path = (
        _resolve_path(audio_model_config_path, resolved_root)
        if audio_model_config_path is not None
        else config_dir / "models" / "audio_cnn.yaml"
    )
    sync_yaml_path = (
        _resolve_path(sync_model_config_path, resolved_root)
        if sync_model_config_path is not None
        else config_dir / "models" / "sync_encoder.yaml"
    )
    fusion_yaml_path = (
        _resolve_path(fusion_model_config_path, resolved_root)
        if fusion_model_config_path is not None
        else config_dir / "models" / "fusion_ragmf.yaml"
    )
    experiment_yaml_path = (
        _resolve_path(experiment_config_path, resolved_root)
        if experiment_config_path is not None
        else config_dir / "experiments" / "research_suite.yaml"
    )
    training_yaml_path = (
        _resolve_path(training_config_path, resolved_root)
        if training_config_path is not None
        else None
    )

    visual_dict = load_yaml_file(visual_yaml_path) if visual_yaml_path.is_file() else {}
    audio_dict = load_yaml_file(audio_yaml_path) if audio_yaml_path.is_file() else {}
    sync_dict = load_yaml_file(sync_yaml_path) if sync_yaml_path.is_file() else {}
    fusion_dict = load_yaml_file(fusion_yaml_path) if fusion_yaml_path.is_file() else {}
    experiment_dict = load_yaml_file(experiment_yaml_path) if experiment_yaml_path.is_file() else {}
    training_dict = (
        load_yaml_file(training_yaml_path)
        if (training_yaml_path is not None and training_yaml_path.is_file())
        else {}
    )

    # Environment overrides for local/remote dataset configuration
    env_dataset_root = os.environ.get("DEEPSHIELD_DATASET_ROOT", "").strip()
    if dataset_root is not None and str(dataset_root).strip():
        data_dict["dataset_root"] = str(dataset_root).strip()
    elif env_dataset_root:
        data_dict["dataset_root"] = env_dataset_root

    remote_dict = dict(data_dict.get("remote", {}))
    env_repo = os.environ.get("DEEPSHIELD_VCAPAV_REPO_ID", "").strip()
    if env_repo:
        remote_dict["repo_id"] = env_repo
    env_mode = os.environ.get("DEEPSHIELD_VCAPAV_ACCESS_MODE", "").strip()
    if env_mode:
        remote_dict["access_mode"] = env_mode
    env_cache_dir = os.environ.get("DEEPSHIELD_VCAPAV_CACHE_DIR", "").strip()
    if env_cache_dir:
        remote_dict["cache_dir"] = str(_resolve_path(env_cache_dir, resolved_root))
    elif "cache_dir" in remote_dict:
        remote_dict["cache_dir"] = str(_resolve_path(remote_dict["cache_dir"], resolved_root))
    else:
        remote_dict["cache_dir"] = str(_resolve_path("data/cache/vcapav", resolved_root))
    env_max_gb = os.environ.get("DEEPSHIELD_VCAPAV_MAX_CACHE_GB", "").strip()
    if env_max_gb:
        remote_dict["max_cache_gb"] = float(env_max_gb)
    data_dict["remote"] = remote_dict

    paths_overrides: dict[str, Any] = {"project_root": resolved_root}
    env_data_dir = os.environ.get("DEEPSHIELD_DATA_DIR", "").strip()
    if env_data_dir:
        base_data = _resolve_path(env_data_dir, resolved_root)
        paths_overrides.update(
            {
                "data_dir": base_data,
                "raw_dir": base_data / "raw",
                "cache_dir": base_data / "cache",
                "interim_dir": base_data / "interim",
                "processed_dir": base_data / "processed",
                "manifests_dir": base_data / "manifests",
            }
        )

    env_artifacts_dir = os.environ.get("DEEPSHIELD_ARTIFACTS_DIR", "").strip()
    if env_artifacts_dir:
        base_artifacts = _resolve_path(env_artifacts_dir, resolved_root)
        paths_overrides.update(
            {
                "artifacts_dir": base_artifacts,
                "checkpoints_dir": base_artifacts / "checkpoints",
                "logs_dir": base_artifacts / "logs",
                "predictions_dir": base_artifacts / "predictions",
                "figures_dir": base_artifacts / "figures",
                "reports_dir": base_artifacts / "reports",
            }
        )

    env_seed = os.environ.get("DEEPSHIELD_SEED", "").strip()
    seed = int(env_seed) if env_seed else data_dict.get("splitting", {}).get("seed", 42)
    log_level = os.environ.get("DEEPSHIELD_LOG_LEVEL", "INFO").strip() or "INFO"

    return ProjectConfig(
        seed=seed,
        log_level=log_level,
        paths=PathsConfig(**paths_overrides),
        data=DataConfig(**data_dict),
        preprocessing=PreprocessingConfig(**preproc_dict),
        visual_model=VisualModelConfig(**visual_dict),
        audio_model=AudioModelConfig(**audio_dict),
        sync_model=SyncModelConfig(**sync_dict),
        fusion_model=FusionModelConfig(**fusion_dict),
        training=TrainingConfig(**training_dict),
        experiment=ExperimentConfig(**experiment_dict),
    )
