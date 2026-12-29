"""Adaptive VCapAV dataset inspection and manifest generation (remote HF & local)."""

from __future__ import annotations

import hashlib
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from deepshield.config import DataConfig
from deepshield.data.labels import VCapAVCategory, try_normalize_label
from deepshield.data.remote import RemoteZipMember, VCapAVRemoteClient
from deepshield.data.schema import (
    DatasetInspectionReport,
    DatasetSample,
    GroupIdSource,
    ManifestSummary,
    RemoteArchiveSummary,
    StorageMode,
)
from deepshield.utils.logger import get_logger

logger = get_logger(__name__)

_YTID_REGEX = re.compile(r"^([A-Za-z0-9_-]{11})_\d+$")


def _compute_sample_id(key: str) -> str:
    return f"vcap_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:12]}"


def parse_video_source_id(source_id: str | None) -> str | None:
    """Extract underlying YouTube video ID from a VGGSound clip ID (`<ytid>_<start>`)."""
    if not source_id:
        return None
    m = _YTID_REGEX.match(source_id.strip())
    return m.group(1) if m else None


def _select_group_id(
    video_source_id: str | None,
    source_id: str | None,
    stem: str,
    sample_id: str,
    group_priority: list[str],
) -> tuple[str, GroupIdSource]:
    for candidate in group_priority:
        if candidate == "video_source_id" and video_source_id:
            return f"vid:{video_source_id}", GroupIdSource.VIDEO_SOURCE_ID
        if candidate == "source_id" and source_id:
            return f"src:{source_id}", GroupIdSource.SOURCE_ID
        if candidate == "filename_stem" and stem:
            return f"stem:{stem}", GroupIdSource.FILENAME_STEM_FALLBACK
        if candidate == "sample_id":
            return f"sample:{sample_id}", GroupIdSource.SAMPLE_ID_FALLBACK
    return f"sample:{sample_id}", GroupIdSource.SAMPLE_ID_FALLBACK


def _strip_suffix(stem: str, suffix: str) -> str:
    if suffix and stem.endswith(suffix):
        return stem[: -len(suffix)]
    return stem


def inspect_vcapav_remote(
    data_config: DataConfig | None = None,
    remote_client: VCapAVRemoteClient | None = None,
    refresh_indexes: bool = False,
) -> DatasetInspectionReport:
    """Inspect remote `WailyWang/VCapAV` archives and central directories via HF Hub."""
    cfg = data_config or DataConfig()
    client = remote_client or VCapAVRemoteClient(cfg.remote)
    warnings: list[str] = []

    try:
        repo_files = client.list_repo_files()
    except Exception as exc:
        return DatasetInspectionReport(
            dataset_name=cfg.dataset_name,
            inspection_mode="remote_hf",
            location=cfg.remote.repo_id,
            exists=False,
            warnings=[f"Failed to query Hugging Face dataset {cfg.remote.repo_id}: {exc}"],
        )

    archive_summaries: list[RemoteArchiveSummary] = []
    stems_by_key: dict[str, set[str]] = {}
    range_verified = False

    for key, spec in cfg.remote.archives.items():
        size_bytes = repo_files.get(spec.archive_path)
        if spec.archive_path not in repo_files:
            archive_summaries.append(
                RemoteArchiveSummary(
                    archive_key=key,
                    archive_path=spec.archive_path,
                    modality=spec.modality,
                    category=spec.category,
                    generator=spec.generator,
                    paradigm=spec.paradigm,
                    size_bytes=None,
                    error=f"Archive missing in HF repo: {spec.archive_path}",
                )
            )
            warnings.append(f"Archive {spec.archive_path} not found in {cfg.remote.repo_id}.")
            continue

        try:
            members = client.list_archive_members(spec.archive_path, refresh=refresh_indexes)
            range_verified = True
            stems_by_key[key] = {_strip_suffix(m.stem, spec.stem_suffix) for m in members}
            archive_summaries.append(
                RemoteArchiveSummary(
                    archive_key=key,
                    archive_path=spec.archive_path,
                    modality=spec.modality,
                    category=spec.category,
                    generator=spec.generator,
                    paradigm=spec.paradigm,
                    size_bytes=size_bytes,
                    member_count=len(members),
                    sample_members=[m.filename for m in members[:3]],
                )
            )
        except Exception as exc:
            archive_summaries.append(
                RemoteArchiveSummary(
                    archive_key=key,
                    archive_path=spec.archive_path,
                    modality=spec.modality,
                    category=spec.category,
                    generator=spec.generator,
                    paradigm=spec.paradigm,
                    size_bytes=size_bytes,
                    error=str(exc),
                )
            )
            warnings.append(f"Failed to read central directory of {spec.archive_path}: {exc}")

    real_v_stems = stems_by_key.get("real_video", set())
    real_a_stems = stems_by_key.get("real_audio", set())
    kling_v_stems = stems_by_key.get("t2v_kling", set())
    kling_a_stems = stems_by_key.get("v2a_mlp_kling", set())

    bonafide_count = len(real_v_stems & real_a_stems)
    t2a_count = sum(
        len(real_v_stems & stems_by_key.get(k, set()))
        for k, spec in cfg.remote.archives.items()
        if spec.paradigm == "T2A"
    )
    v2a_count = sum(
        len(real_v_stems & stems_by_key.get(k, set()))
        for k, spec in cfg.remote.archives.items()
        if spec.paradigm == "V2A" and k != "v2a_mlp_kling"
    )
    t2v_count = len(kling_v_stems & real_a_stems)
    av_count = len(kling_v_stems & kling_a_stems)

    all_sources = set()
    for s in stems_by_key.values():
        all_sources |= s

    return DatasetInspectionReport(
        dataset_name=cfg.dataset_name,
        inspection_mode="remote_hf",
        location=cfg.remote.repo_id,
        exists=True,
        total_archives_or_files=len(repo_files),
        archives=archive_summaries,
        unique_source_ids=len(all_sources),
        kling_overlap_count=len(kling_v_stems & real_v_stems),
        category_counts_estimated={
            VCapAVCategory.BONAFIDE.value: bonafide_count,
            VCapAVCategory.SYNTHETIC_AUDIO_T2A.value: t2a_count,
            VCapAVCategory.SYNTHETIC_AUDIO_V2A.value: v2a_count,
            VCapAVCategory.SYNTHETIC_VIDEO_T2V.value: t2v_count,
            VCapAVCategory.SYNTHETIC_AV.value: av_count,
        },
        remote_range_access_verified=range_verified,
        warnings=warnings,
    )


def inspect_dataset_structure(
    dataset_root: Path | str | None = None,
    data_config: DataConfig | None = None,
    remote_client: VCapAVRemoteClient | None = None,
) -> DatasetInspectionReport:
    """Inspect either local `dataset_root` (if set) or remote Hugging Face `WailyWang/VCapAV`."""
    cfg = data_config or DataConfig()
    effective_root = dataset_root if dataset_root is not None else cfg.dataset_root
    if effective_root is None:
        return inspect_vcapav_remote(cfg, remote_client=remote_client)

    root = Path(effective_root).expanduser().resolve()
    if not root.is_dir():
        return DatasetInspectionReport(
            dataset_name=cfg.dataset_name,
            inspection_mode="local",
            location=str(root),
            exists=False,
            warnings=[f"Local dataset root does not exist: {root}"],
        )

    media_exts = set(cfg.video_extensions) | set(cfg.audio_extensions)
    ignore_dirs = set(cfg.ignore_directories)
    total_files = 0
    stems: set[str] = set()
    cat_counts: Counter[str] = Counter()

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in ignore_dirs)
        rel_dir = Path(dirpath).relative_to(root)
        matched_cat = None
        for part in rel_dir.parts:
            matched_cat = try_normalize_label(part, extra_aliases=cfg.category_aliases)
            if matched_cat is not None:
                break
        for fname in filenames:
            p = Path(dirpath) / fname
            if p.suffix.lower() in media_exts:
                total_files += 1
                stems.add(p.stem)
                if matched_cat is not None:
                    cat_counts[matched_cat.value] += 1

    return DatasetInspectionReport(
        dataset_name=cfg.dataset_name,
        inspection_mode="local",
        location=str(root),
        exists=True,
        total_archives_or_files=total_files,
        unique_source_ids=len(stems),
        category_counts_estimated=dict(sorted(cat_counts.items())),
        remote_range_access_verified=False,
    )


def _make_sample(
    source_id: str,
    category: VCapAVCategory,
    storage_mode: StorageMode,
    video_archive: str | None,
    video_member: str | None,
    audio_archive: str | None,
    audio_member: str | None,
    relative_path: str,
    generation_paradigm: str,
    video_generator: str,
    audio_generator: str,
    source_category: str,
    label_source: str,
    group_priority: list[str],
    notes: str | None = None,
) -> DatasetSample:
    key = f"{category.value}|{source_id}|{relative_path}|{audio_archive or ''}|{audio_member or ''}"
    sample_id = _compute_sample_id(key)
    video_source_id = parse_video_source_id(source_id)
    group_id, group_src = _select_group_id(
        video_source_id=video_source_id,
        source_id=source_id,
        stem=source_id,
        sample_id=sample_id,
        group_priority=group_priority,
    )
    return DatasetSample(
        sample_id=sample_id,
        relative_path=relative_path,
        storage_mode=storage_mode,
        source_id=source_id,
        video_source_id=video_source_id,
        video_archive=video_archive,
        video_member=video_member,
        audio_archive=audio_archive,
        audio_member=audio_member,
        label=category,
        label_id=category.class_id,
        video_is_synthetic=category.video_is_synthetic,
        audio_is_synthetic=category.audio_is_synthetic,
        is_synthetic=category.is_synthetic,
        authenticity=category.authenticity,
        generation_paradigm=generation_paradigm,
        video_generator=video_generator,
        audio_generator=audio_generator,
        source_category=source_category,
        label_source=label_source,
        group_id=group_id,
        group_id_source=group_src,
        notes=notes,
    )


def build_vcapav_remote_manifest(
    data_config: DataConfig | None = None,
    manifest_path: Path | str | None = None,
    remote_client: VCapAVRemoteClient | None = None,
    max_source_ids: int | None = None,
) -> tuple[list[DatasetSample], ManifestSummary]:
    """Build a standardized VCapAV manifest from remote HF Hub ZIP central directories."""
    cfg = data_config or DataConfig()
    client = remote_client or VCapAVRemoteClient(cfg.remote)
    limit_sources = max_source_ids if max_source_ids is not None else cfg.max_source_ids

    # Read central directories (no media files downloaded)
    by_archive: dict[str, dict[str, RemoteZipMember]] = {}
    warnings: list[str] = []

    for key, spec in cfg.remote.archives.items():
        if not cfg.include_kling_t2v and key in ("t2v_kling", "v2a_mlp_kling"):
            continue
        try:
            members = client.list_archive_members(spec.archive_path)
            by_archive[key] = {
                _strip_suffix(m.stem, spec.stem_suffix): m for m in members
            }
        except Exception as exc:
            warnings.append(f"Skipped archive {spec.archive_path}: {exc}")

    real_videos = by_archive.get("real_video", {})
    real_audios = by_archive.get("real_audio", {})
    kling_videos = by_archive.get("t2v_kling", {})

    if not real_videos:
        raise RuntimeError(
            "Unable to index `real_video` archive (VGGsound_test_14923_video_cut.zip) from VCapAV."
        )

    all_real_ids = sorted(real_videos.keys())
    if limit_sources is not None and limit_sources > 0 and len(all_real_ids) > limit_sources:
        # Prioritize source IDs that also have Kling T2V clips so subset manifests represent all 5 categories.
        kling_shared = [sid for sid in all_real_ids if sid in kling_videos]
        non_kling = [sid for sid in all_real_ids if sid not in kling_videos]
        if cfg.prioritize_all_kling and cfg.include_kling_t2v:
            n_kling = min(len(kling_shared), limit_sources)
        else:
            n_kling = min(len(kling_shared), max(1, limit_sources // 3)) if cfg.include_kling_t2v else 0
        selected_ids = sorted(kling_shared[:n_kling] + non_kling[: limit_sources - n_kling])
    else:
        selected_ids = all_real_ids

    samples: list[DatasetSample] = []
    real_v_spec = cfg.remote.archives["real_video"]
    real_a_spec = cfg.remote.archives.get("real_audio")

    for sid in selected_ids:
        v_mem = real_videos[sid]

        # 1. BONAFIDE (Real video + Real audio)
        if sid in real_audios and real_a_spec is not None:
            a_mem = real_audios[sid]
            samples.append(
                _make_sample(
                    source_id=sid,
                    category=VCapAVCategory.BONAFIDE,
                    storage_mode=StorageMode.REMOTE_HF_ZIP,
                    video_archive=real_v_spec.archive_path,
                    video_member=v_mem.filename,
                    audio_archive=real_a_spec.archive_path,
                    audio_member=a_mem.filename,
                    relative_path=f"{real_v_spec.archive_path}::{v_mem.filename}",
                    generation_paradigm="real",
                    video_generator="real",
                    audio_generator="real",
                    source_category="VGGsound_real",
                    label_source="hf_archive_pairing",
                    group_priority=cfg.splitting.group_priority,
                )
            )

        # 2 & 3. SYNTHETIC_AUDIO_T2A and SYNTHETIC_AUDIO_V2A (Real video + Synthetic audio)
        for key, spec in cfg.remote.archives.items():
            if spec.modality != "audio" or key in ("real_audio", "v2a_mlp_kling"):
                continue
            arch_map = by_archive.get(key, {})
            if sid not in arch_map:
                continue
            a_mem = arch_map[sid]
            cat = VCapAVCategory(spec.category)
            samples.append(
                _make_sample(
                    source_id=sid,
                    category=cat,
                    storage_mode=StorageMode.REMOTE_HF_ZIP,
                    video_archive=real_v_spec.archive_path,
                    video_member=v_mem.filename,
                    audio_archive=spec.archive_path,
                    audio_member=a_mem.filename,
                    relative_path=f"{real_v_spec.archive_path}::{v_mem.filename}",
                    generation_paradigm=spec.paradigm,
                    video_generator="real",
                    audio_generator=spec.generator,
                    source_category=key,
                    label_source="hf_archive_pairing",
                    group_priority=cfg.splitting.group_priority,
                )
            )

        # 4 & 5. SYNTHETIC_VIDEO_T2V and SYNTHETIC_AV (Kling synthetic video)
        if cfg.include_kling_t2v and sid in kling_videos:
            k_spec = cfg.remote.archives["t2v_kling"]
            kv_mem = kling_videos[sid]
            if sid in real_audios and real_a_spec is not None:
                samples.append(
                    _make_sample(
                        source_id=sid,
                        category=VCapAVCategory.SYNTHETIC_VIDEO_T2V,
                        storage_mode=StorageMode.REMOTE_HF_ZIP,
                        video_archive=k_spec.archive_path,
                        video_member=kv_mem.filename,
                        audio_archive=real_a_spec.archive_path,
                        audio_member=real_audios[sid].filename,
                        relative_path=f"{k_spec.archive_path}::{kv_mem.filename}",
                        generation_paradigm="T2V",
                        video_generator=k_spec.generator,
                        audio_generator="real",
                        source_category="t2v_kling",
                        label_source="hf_archive_pairing",
                        group_priority=cfg.splitting.group_priority,
                    )
                )

            k_a_map = by_archive.get("v2a_mlp_kling", {})
            k_a_spec = cfg.remote.archives.get("v2a_mlp_kling")
            if sid in k_a_map and k_a_spec is not None:
                samples.append(
                    _make_sample(
                        source_id=sid,
                        category=VCapAVCategory.SYNTHETIC_AV,
                        storage_mode=StorageMode.REMOTE_HF_ZIP,
                        video_archive=k_spec.archive_path,
                        video_member=kv_mem.filename,
                        audio_archive=k_a_spec.archive_path,
                        audio_member=k_a_map[sid].filename,
                        relative_path=f"{k_spec.archive_path}::{kv_mem.filename}",
                        generation_paradigm="T2V+V2A",
                        video_generator=k_spec.generator,
                        audio_generator=k_a_spec.generator,
                        source_category="t2v_kling+v2a_mlp_kling",
                        label_source="hf_archive_pairing",
                        group_priority=cfg.splitting.group_priority,
                    )
                )

    summary = _summarize_samples(
        samples=samples,
        dataset_source=cfg.remote.repo_id,
        manifest_path=str(manifest_path) if manifest_path is not None else "<in-memory>",
        storage_mode=StorageMode.REMOTE_HF_ZIP.value,
        warnings=warnings,
    )
    if manifest_path is not None:
        save_manifest(samples, manifest_path)
    return samples, summary


def build_local_vcapav_manifest(
    dataset_root: Path | str,
    data_config: DataConfig | None = None,
    manifest_path: Path | str | None = None,
) -> tuple[list[DatasetSample], ManifestSummary]:
    """Build a VCapAV manifest from a local extracted directory tree."""
    cfg = data_config or DataConfig()
    root = Path(dataset_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Local dataset root does not exist: {root}")

    video_exts = set(cfg.video_extensions)
    audio_exts = set(cfg.audio_extensions)
    ignore_dirs = set(cfg.ignore_directories)

    videos_by_cat_stem: dict[tuple[str, str], Path] = {}
    audios_by_cat_stem: dict[tuple[str, str], tuple[Path, str, str]] = {}
    real_videos: dict[str, Path] = {}
    real_audios: dict[str, Path] = {}

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in ignore_dirs)
        rel_dir = Path(dirpath).relative_to(root)

        cat: VCapAVCategory | None = None
        raw_cat = "unknown"
        for part in rel_dir.parts:
            resolved = try_normalize_label(part, extra_aliases=cfg.category_aliases)
            if resolved is not None:
                cat = resolved
                raw_cat = part
                break

        for fname in sorted(filenames):
            file_path = Path(dirpath) / fname
            ext = file_path.suffix.lower()
            stem = _strip_suffix(file_path.stem, "_0")
            if ext in video_exts:
                if cat is None or cat == VCapAVCategory.BONAFIDE:
                    real_videos.setdefault(stem, file_path)
                if cat is not None:
                    videos_by_cat_stem[(cat.value, stem)] = file_path
            elif ext in audio_exts:
                if cat == VCapAVCategory.BONAFIDE:
                    real_audios.setdefault(stem, file_path)
                elif cat is not None:
                    audios_by_cat_stem[(cat.value, stem)] = (file_path, raw_cat, file_path.parent.name)

    samples: list[DatasetSample] = []
    # Pair explicit category video files first
    for (cat_val, stem), vid_path in sorted(videos_by_cat_stem.items()):
        cat = VCapAVCategory(cat_val)
        rel_v = vid_path.relative_to(root).as_posix()
        aud_rel: str | None = None
        if cat == VCapAVCategory.BONAFIDE and stem in real_audios:
            aud_rel = real_audios[stem].relative_to(root).as_posix()
        elif cat == VCapAVCategory.SYNTHETIC_VIDEO_T2V and stem in real_audios:
            aud_rel = real_audios[stem].relative_to(root).as_posix()
        elif (cat_val, stem) in audios_by_cat_stem:
            aud_rel = audios_by_cat_stem[(cat_val, stem)][0].relative_to(root).as_posix()
        else:
            companion_wav = vid_path.with_suffix(".wav")
            if companion_wav.is_file():
                aud_rel = companion_wav.relative_to(root).as_posix()

        samples.append(
            _make_sample(
                source_id=stem,
                category=cat,
                storage_mode=StorageMode.LOCAL_FILE,
                video_archive=None,
                video_member=rel_v,
                audio_archive=None,
                audio_member=aud_rel,
                relative_path=rel_v,
                generation_paradigm="T2V" if cat.video_is_synthetic else "real",
                video_generator="kling_t2v" if cat.video_is_synthetic else "real",
                audio_generator="real" if not cat.audio_is_synthetic else cat.value.lower(),
                source_category=vid_path.parent.name,
                label_source="local_directory_structure",
                group_priority=cfg.splitting.group_priority,
            )
        )

    # Pair standalone synthetic audio directories with real videos
    for (cat_val, stem), (aud_path, raw_cat, gen_dir) in sorted(audios_by_cat_stem.items()):
        cat = VCapAVCategory(cat_val)
        if cat not in (VCapAVCategory.SYNTHETIC_AUDIO_T2A, VCapAVCategory.SYNTHETIC_AUDIO_V2A):
            continue
        vid_path = real_videos.get(stem)
        rel_v = vid_path.relative_to(root).as_posix() if vid_path else aud_path.relative_to(root).as_posix()
        rel_a = aud_path.relative_to(root).as_posix()
        samples.append(
            _make_sample(
                source_id=stem,
                category=cat,
                storage_mode=StorageMode.LOCAL_FILE,
                video_archive=None,
                video_member=rel_v if vid_path else None,
                audio_archive=None,
                audio_member=rel_a,
                relative_path=f"{rel_v}|{rel_a}",
                generation_paradigm="T2A" if cat == VCapAVCategory.SYNTHETIC_AUDIO_T2A else "V2A",
                video_generator="real",
                audio_generator=gen_dir.lower(),
                source_category=raw_cat,
                label_source="local_directory_structure",
                group_priority=cfg.splitting.group_priority,
            )
        )

    summary = _summarize_samples(
        samples=samples,
        dataset_source=str(root),
        manifest_path=str(manifest_path) if manifest_path is not None else "<in-memory>",
        storage_mode=StorageMode.LOCAL_FILE.value,
        warnings=[],
    )
    if manifest_path is not None:
        save_manifest(samples, manifest_path)
    return samples, summary


def build_manifest(
    dataset_root: Path | str | None = None,
    data_config: DataConfig | None = None,
    manifest_path: Path | str | None = None,
    remote_client: VCapAVRemoteClient | None = None,
    max_source_ids: int | None = None,
) -> tuple[list[DatasetSample], ManifestSummary]:
    """Build a VCapAV manifest from local directory (if set) or remote Hugging Face Hub."""
    cfg = data_config or DataConfig()
    effective_root = dataset_root if dataset_root is not None else cfg.dataset_root
    if effective_root is not None:
        return build_local_vcapav_manifest(
            effective_root, data_config=cfg, manifest_path=manifest_path
        )
    return build_vcapav_remote_manifest(
        data_config=cfg,
        manifest_path=manifest_path,
        remote_client=remote_client,
        max_source_ids=max_source_ids,
    )


def _summarize_samples(
    samples: list[DatasetSample],
    dataset_source: str,
    manifest_path: str,
    storage_mode: str,
    warnings: list[str],
) -> ManifestSummary:
    class_counts = Counter(s.label.value for s in samples)
    gen_counts = Counter(s.audio_generator for s in samples)
    group_counts = Counter(s.group_id_source.value for s in samples)
    unique_sources = len({s.source_id for s in samples if s.source_id})
    missing_sources = sum(1 for s in samples if not s.source_id)

    return ManifestSummary(
        dataset_source=dataset_source,
        manifest_path=manifest_path,
        storage_mode=storage_mode,
        included_samples=len(samples),
        unique_source_ids=unique_sources,
        class_counts=dict(sorted(class_counts.items())),
        generator_counts=dict(sorted(gen_counts.items())),
        group_id_source_counts=dict(sorted(group_counts.items())),
        missing_source_id_count=missing_sources,
        warnings=list(warnings),
    )


def samples_to_dataframe(samples: list[DatasetSample]) -> pd.DataFrame:
    """Convert a list of `DatasetSample` records into a normalized DataFrame."""
    if not samples:
        return pd.DataFrame(columns=list(DatasetSample.model_fields.keys()))
    return pd.DataFrame([s.model_dump(mode="json") for s in samples])


def save_manifest(samples: list[DatasetSample], output_path: Path | str) -> Path:
    """Persist manifest samples to CSV or JSONL format."""
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    df = samples_to_dataframe(samples)
    ext = path.suffix.lower()
    if ext == ".csv":
        df.to_csv(path, index=False)
    elif ext == ".jsonl":
        df.to_json(path, orient="records", lines=True)
    else:
        raise ValueError(f"Unsupported manifest output format {ext!r}; use .csv or .jsonl.")
    return path


def load_manifest(manifest_path: Path | str) -> list[DatasetSample]:
    """Load and validate VCapAV manifest records from CSV or JSONL."""
    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    ext = path.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(
            path,
            dtype={
                "sample_id": str,
                "relative_path": str,
                "storage_mode": str,
                "source_id": str,
                "video_source_id": str,
                "video_archive": str,
                "video_member": str,
                "audio_archive": str,
                "audio_member": str,
                "label": str,
                "authenticity": str,
                "generation_paradigm": str,
                "video_generator": str,
                "audio_generator": str,
                "source_category": str,
                "label_source": str,
                "group_id": str,
                "group_id_source": str,
                "split": str,
                "notes": str,
            },
            keep_default_na=True,
        )
    elif ext == ".jsonl":
        df = pd.read_json(path, lines=True, dtype=False)
    else:
        raise ValueError(f"Unsupported manifest format {ext!r}; expected .csv or .jsonl.")

    if df.empty:
        return []

    records: list[DatasetSample] = []
    for raw_row in df.to_dict(orient="records"):
        cleaned = {k: (None if pd.isna(v) else v) for k, v in raw_row.items()}
        records.append(DatasetSample(**cleaned))
    return records
