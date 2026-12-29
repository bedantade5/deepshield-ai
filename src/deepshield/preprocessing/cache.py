"""VCapAV sample preprocessing orchestration (remote HF or local) and disk caching."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from deepshield.config import PreprocessingConfig, ProjectConfig
from deepshield.data.remote import VCapAVRemoteClient
from deepshield.data.schema import DatasetSample, StorageMode
from deepshield.preprocessing.audio import extract_audio_features
from deepshield.preprocessing.media_probe import probe_media
from deepshield.preprocessing.quality import ModalityQualityReport, assess_modality_quality
from deepshield.preprocessing.synchronization import align_audio_video_windows
from deepshield.preprocessing.video import decode_video_frames
from deepshield.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ProcessedSample:
    """Cached multimodal preprocessing outputs for a single VCapAV sample."""

    sample_id: str
    relative_path: str
    label: str
    label_id: int
    video_is_synthetic: bool
    audio_is_synthetic: bool
    split: str | None
    scene_frames: np.ndarray  # uint8 [T_v, H_s, W_s, 3]
    video_timestamps_sec: np.ndarray  # float64 [T_v]
    frame_valid_mask: np.ndarray  # bool [T_v]
    frame_motion: np.ndarray  # float32 [T_v]
    log_mel: np.ndarray  # float32 [n_mels, T_a]
    mel_timestamps_sec: np.ndarray  # float64 [T_a]
    audio_available: bool
    window_timestamps_sec: np.ndarray  # float64 [W, 2]
    window_frame_indices: np.ndarray  # int64 [W, L_v_win]
    window_mel_bounds: np.ndarray  # int64 [W, 2]
    window_valid_mask: np.ndarray  # bool [W]
    quality: ModalityQualityReport
    config_fingerprint: str
    valid: bool
    warnings: list[str]
    error: str | None = None


def compute_preprocessing_fingerprint(config: PreprocessingConfig) -> str:
    payload = {
        "video": config.video.model_dump(mode="json"),
        "audio": config.audio.model_dump(mode="json"),
        "synchronization": config.synchronization.model_dump(mode="json"),
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def resolve_cache_root(
    project_config: ProjectConfig | None = None,
    preprocessing_config: PreprocessingConfig | None = None,
    processed_dir: Path | str | None = None,
) -> Path:
    pre_cfg = preprocessing_config or (
        project_config.preprocessing if project_config else PreprocessingConfig()
    )
    if processed_dir is not None:
        base = Path(processed_dir).expanduser().resolve()
    elif pre_cfg.cache_dir is not None:
        base = Path(pre_cfg.cache_dir).expanduser().resolve()
    elif project_config is not None:
        base = project_config.paths.processed_dir
    else:
        base = Path("data/processed").resolve()
    return base / compute_preprocessing_fingerprint(pre_cfg)


def sample_cache_path(cache_root: Path, sample_id: str) -> Path:
    return cache_root / "samples" / f"{sample_id}.npz"


def save_processed_sample(processed: ProcessedSample, output_path: Path | str) -> Path:
    target = Path(output_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.stem}.{os.getpid()}.tmp.npz")

    metadata = {
        "sample_id": processed.sample_id,
        "relative_path": processed.relative_path,
        "label": processed.label,
        "label_id": processed.label_id,
        "video_is_synthetic": processed.video_is_synthetic,
        "audio_is_synthetic": processed.audio_is_synthetic,
        "split": processed.split,
        "audio_available": processed.audio_available,
        "config_fingerprint": processed.config_fingerprint,
        "valid": processed.valid,
        "warnings": processed.warnings,
        "error": processed.error,
        "quality": processed.quality.model_dump(mode="json"),
    }

    np.savez_compressed(
        tmp_path,
        scene_frames=processed.scene_frames,
        video_timestamps_sec=processed.video_timestamps_sec,
        frame_valid_mask=processed.frame_valid_mask,
        frame_motion=processed.frame_motion,
        log_mel=processed.log_mel,
        mel_timestamps_sec=processed.mel_timestamps_sec,
        window_timestamps_sec=processed.window_timestamps_sec,
        window_frame_indices=processed.window_frame_indices,
        window_mel_bounds=processed.window_mel_bounds,
        window_valid_mask=processed.window_valid_mask,
        quality_vector=processed.quality.to_feature_vector(),
        metadata_json=np.asarray(json.dumps(metadata)),
    )
    os.replace(tmp_path, target)
    return target


def load_processed_sample(cache_path: Path | str) -> ProcessedSample:
    path = Path(cache_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Processed cache file not found: {path}")

    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata_json"].item()))
        quality = ModalityQualityReport(**metadata["quality"])
        return ProcessedSample(
            sample_id=metadata["sample_id"],
            relative_path=metadata["relative_path"],
            label=metadata["label"],
            label_id=int(metadata["label_id"]),
            video_is_synthetic=bool(metadata["video_is_synthetic"]),
            audio_is_synthetic=bool(metadata["audio_is_synthetic"]),
            split=metadata.get("split"),
            scene_frames=archive["scene_frames"],
            video_timestamps_sec=archive["video_timestamps_sec"],
            frame_valid_mask=archive["frame_valid_mask"],
            frame_motion=archive["frame_motion"],
            log_mel=archive["log_mel"],
            mel_timestamps_sec=archive["mel_timestamps_sec"],
            audio_available=bool(metadata["audio_available"]),
            window_timestamps_sec=archive["window_timestamps_sec"],
            window_frame_indices=archive["window_frame_indices"],
            window_mel_bounds=archive["window_mel_bounds"],
            window_valid_mask=archive["window_valid_mask"],
            quality=quality,
            config_fingerprint=metadata["config_fingerprint"],
            valid=bool(metadata["valid"]),
            warnings=list(metadata.get("warnings", [])),
            error=metadata.get("error"),
        )


def _resolve_sample_media_paths(
    sample: DatasetSample,
    dataset_root: Path | str | None,
    remote_client: VCapAVRemoteClient | None,
) -> tuple[Path | None, Path | None, list[str]]:
    """Resolve local or remote-cached `(video_path, audio_path)` for `sample`."""
    warnings: list[str] = []
    if sample.storage_mode == StorageMode.REMOTE_HF_ZIP:
        if remote_client is None:
            raise ValueError(
                f"Sample {sample.sample_id} uses remote_hf_zip storage; remote_client is required."
            )
        vid_path = (
            remote_client.fetch_member(sample.video_archive, sample.video_member)
            if (sample.video_archive and sample.video_member)
            else None
        )
        aud_path = (
            remote_client.fetch_member(sample.audio_archive, sample.audio_member)
            if (sample.audio_archive and sample.audio_member)
            else None
        )
        return vid_path, aud_path, warnings

    if dataset_root is None:
        raise ValueError("dataset_root is required for local_file samples.")
    root = Path(dataset_root).expanduser().resolve()
    vid_path = root / (sample.video_member or sample.relative_path)
    aud_path = (root / sample.audio_member) if sample.audio_member else None
    return vid_path, aud_path, warnings


def preprocess_sample(
    sample: DatasetSample,
    dataset_root: Path | str | None = None,
    config: PreprocessingConfig | None = None,
    remote_client: VCapAVRemoteClient | None = None,
) -> ProcessedSample:
    """Run visual scene + environmental audio preprocessing on a single VCapAV sample."""
    cfg = config or PreprocessingConfig()
    fingerprint = compute_preprocessing_fingerprint(cfg)
    scene_w, scene_h = cfg.video.frame_size

    try:
        video_path, audio_path, resolve_warnings = _resolve_sample_media_paths(
            sample, dataset_root=dataset_root, remote_client=remote_client
        )
    except Exception as exc:
        empty_scenes = np.zeros((0, scene_h, scene_w, 3), dtype=np.uint8)
        empty_ts = np.empty((0,), dtype=np.float64)
        empty_bool = np.empty((0,), dtype=bool)
        empty_float = np.empty((0,), dtype=np.float32)
        empty_mel = np.zeros((cfg.audio.n_mels, 0), dtype=np.float32)
        return ProcessedSample(
            sample_id=sample.sample_id,
            relative_path=sample.relative_path,
            label=sample.label.value,
            label_id=sample.label_id,
            video_is_synthetic=sample.video_is_synthetic,
            audio_is_synthetic=sample.audio_is_synthetic,
            split=sample.split.value if sample.split else None,
            scene_frames=empty_scenes,
            video_timestamps_sec=empty_ts,
            frame_valid_mask=empty_bool,
            frame_motion=empty_float,
            log_mel=empty_mel,
            mel_timestamps_sec=empty_ts,
            audio_available=False,
            window_timestamps_sec=np.zeros((0, 2), dtype=np.float64),
            window_frame_indices=np.zeros((0, 1), dtype=np.int64),
            window_mel_bounds=np.zeros((0, 2), dtype=np.int64),
            window_valid_mask=empty_bool,
            quality=ModalityQualityReport(audio_reason=str(exc)),
            config_fingerprint=fingerprint,
            valid=False,
            warnings=[str(exc)],
            error=str(exc),
        )

    probe = probe_media(video_path, ffmpeg_path=cfg.audio.ffmpeg_path) if video_path is not None else None
    start_offset = probe.video_start_time_sec if probe else 0.0
    decoded = (
        decode_video_frames(video_path, config=cfg.video, start_time_offset_sec=start_offset)
        if video_path is not None
        else decode_video_frames(Path("__missing__"), config=cfg.video)
    )
    extracted_audio = extract_audio_features(
        media_path=video_path if video_path is not None else Path("__missing__"),
        config=cfg.audio,
        audio_override_path=audio_path,
    )

    warnings = [*resolve_warnings, *decoded.warnings, *extracted_audio.warnings]
    quality = assess_modality_quality(decoded_video=decoded, extracted_audio=extracted_audio)

    if not decoded.valid:
        empty_scenes = np.zeros((0, scene_h, scene_w, 3), dtype=np.uint8)
        empty_ts = np.empty((0,), dtype=np.float64)
        empty_bool = np.empty((0,), dtype=bool)
        empty_float = np.empty((0,), dtype=np.float32)
        sync = align_audio_video_windows(
            video_timestamps_sec=empty_ts,
            mel_timestamps_sec=extracted_audio.mel_timestamps_sec,
            sync_config=cfg.synchronization,
            video_config=cfg.video,
            audio_config=cfg.audio,
            audio_available=extracted_audio.audio_available,
        )
        return ProcessedSample(
            sample_id=sample.sample_id,
            relative_path=sample.relative_path,
            label=sample.label.value,
            label_id=sample.label_id,
            video_is_synthetic=sample.video_is_synthetic,
            audio_is_synthetic=sample.audio_is_synthetic,
            split=sample.split.value if sample.split else None,
            scene_frames=empty_scenes,
            video_timestamps_sec=empty_ts,
            frame_valid_mask=empty_bool,
            frame_motion=empty_float,
            log_mel=extracted_audio.log_mel,
            mel_timestamps_sec=extracted_audio.mel_timestamps_sec,
            audio_available=extracted_audio.audio_available,
            window_timestamps_sec=sync.window_timestamps_sec,
            window_frame_indices=sync.window_frame_indices,
            window_mel_bounds=sync.window_mel_bounds,
            window_valid_mask=sync.window_valid_mask,
            quality=quality,
            config_fingerprint=fingerprint,
            valid=False,
            warnings=warnings,
            error=decoded.error or "video_decode_failed",
        )

    n_frames = decoded.frames.shape[0]
    frame_valid_mask = np.ones((n_frames,), dtype=bool)
    sync = align_audio_video_windows(
        video_timestamps_sec=decoded.timestamps_sec,
        mel_timestamps_sec=extracted_audio.mel_timestamps_sec,
        sync_config=cfg.synchronization,
        video_config=cfg.video,
        audio_config=cfg.audio,
        audio_available=extracted_audio.audio_available,
    )

    return ProcessedSample(
        sample_id=sample.sample_id,
        relative_path=sample.relative_path,
        label=sample.label.value,
        label_id=sample.label_id,
        video_is_synthetic=sample.video_is_synthetic,
        audio_is_synthetic=sample.audio_is_synthetic,
        split=sample.split.value if sample.split else None,
        scene_frames=decoded.frames,
        video_timestamps_sec=decoded.timestamps_sec,
        frame_valid_mask=frame_valid_mask,
        frame_motion=decoded.frame_motion,
        log_mel=extracted_audio.log_mel,
        mel_timestamps_sec=extracted_audio.mel_timestamps_sec,
        audio_available=extracted_audio.audio_available,
        window_timestamps_sec=sync.window_timestamps_sec,
        window_frame_indices=sync.window_frame_indices,
        window_mel_bounds=sync.window_mel_bounds,
        window_valid_mask=sync.window_valid_mask,
        quality=quality,
        config_fingerprint=fingerprint,
        valid=True,
        warnings=warnings,
    )


def run_preprocessing_pipeline(
    samples: list[DatasetSample],
    cache_root: Path | str,
    dataset_root: Path | str | None = None,
    config: PreprocessingConfig | None = None,
    remote_client: VCapAVRemoteClient | None = None,
    overwrite: bool = False,
    limit: int | None = None,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Process a collection of VCapAV samples and persist cached tensors + index CSV."""
    cfg = config or PreprocessingConfig()
    resolved_cache = Path(cache_root).expanduser().resolve()
    resolved_cache.mkdir(parents=True, exist_ok=True)

    target_samples = samples[:limit] if (limit is not None and limit > 0) else samples
    workers = max(1, int(max_workers if max_workers is not None else max(1, cfg.num_workers)))

    def _process_one(sample: DatasetSample) -> tuple[dict[str, Any], bool, bool, bool, bool, str]:
        out_path = sample_cache_path(resolved_cache, sample.sample_id)
        loaded: ProcessedSample | None = None
        was_reused = False

        if not overwrite and cfg.skip_existing and out_path.is_file():
            try:
                loaded = load_processed_sample(out_path)
                was_reused = True
            except Exception as exc:
                logger.warning("Corrupt cache at %s (%s); recomputing.", out_path, exc)
                loaded = None

        if loaded is None:
            loaded = preprocess_sample(
                sample=sample,
                dataset_root=dataset_root,
                config=cfg,
                remote_client=remote_client,
            )
            save_processed_sample(loaded, out_path)

        row = {
            "sample_id": loaded.sample_id,
            "source_id": sample.source_id,
            "relative_path": loaded.relative_path,
            "label": loaded.label,
            "label_id": loaded.label_id,
            "split": loaded.split,
            "cache_path": out_path.relative_to(resolved_cache).as_posix(),
            "valid": loaded.valid,
            "audio_available": loaded.audio_available,
            "num_video_frames": int(loaded.scene_frames.shape[0]),
            "num_mel_frames": int(loaded.log_mel.shape[1]),
            "num_sync_windows": int(loaded.window_timestamps_sec.shape[0]),
            "visual_quality_score": loaded.quality.visual_quality_score,
            "audio_quality_score": loaded.quality.audio_quality_score,
            "error": loaded.error,
        }
        return (
            row,
            not was_reused,
            was_reused,
            not loaded.valid,
            not loaded.audio_available,
            loaded.split or "unassigned",
        )

    results_by_idx: list[tuple[dict[str, Any], bool, bool, bool, bool, str] | None] = [
        None
    ] * len(target_samples)

    if workers <= 1 or len(target_samples) <= 1:
        for idx, sample in enumerate(target_samples):
            results_by_idx[idx] = _process_one(sample)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(target_samples):
                logger.info("Preprocessed %d/%d samples.", idx + 1, len(target_samples))
    else:
        logger.info("Running preprocessing across %d worker threads for %d samples...", workers, len(target_samples))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fut_to_idx = {
                pool.submit(_process_one, sample): idx
                for idx, sample in enumerate(target_samples)
            }
            done_count = 0
            for fut in as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                results_by_idx[idx] = fut.result()
                done_count += 1
                if done_count % 50 == 0 or done_count == len(target_samples):
                    logger.info("Preprocessed %d/%d samples.", done_count, len(target_samples))

    index_rows: list[dict[str, Any]] = []
    processed_new = 0
    reused_cached = 0
    invalid_count = 0
    missing_audio_count = 0
    split_counts: Counter[str] = Counter()

    for res in results_by_idx:
        assert res is not None
        row, is_new, is_reused, is_inv, is_no_aud, sp_name = res
        index_rows.append(row)
        if is_new:
            processed_new += 1
        if is_reused:
            reused_cached += 1
        if is_inv:
            invalid_count += 1
        if is_no_aud:
            missing_audio_count += 1
        split_counts[sp_name] += 1

    index_path = resolved_cache / "index.csv"
    pd.DataFrame(index_rows).to_csv(index_path, index=False)

    summary: dict[str, Any] = {
        "cache_root": str(resolved_cache),
        "index_path": str(index_path),
        "config_fingerprint": compute_preprocessing_fingerprint(cfg),
        "requested_samples": len(target_samples),
        "processed_new": processed_new,
        "reused_cached": reused_cached,
        "invalid_samples": invalid_count,
        "missing_audio_samples": missing_audio_count,
        "split_counts": dict(sorted(split_counts.items())),
    }
    if remote_client is not None:
        summary["remote_cache_stats"] = remote_client.cache.stats()
    return summary
