"""Dataset and manifest verification helpers for VCapAV (remote HF & local)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from deepshield.config import DataConfig
from deepshield.data.manifest import inspect_dataset_structure, load_manifest
from deepshield.data.remote import VCapAVRemoteClient
from deepshield.data.schema import DatasetSample, StorageMode, VerificationReport
from deepshield.data.splitting import validate_splits


def verify_manifest(
    manifest_path: Path | str,
    dataset_root: Path | str | None = None,
    data_config: DataConfig | None = None,
    remote_client: VCapAVRemoteClient | None = None,
    check_remote_index: bool = False,
) -> VerificationReport:
    """Verify VCapAV manifest integrity, uniqueness, source availability, and split safety."""
    path = Path(manifest_path).expanduser().resolve()
    errors: list[str] = []
    warnings: list[str] = []

    try:
        samples: list[DatasetSample] = load_manifest(path)
    except Exception as exc:
        return VerificationReport(
            target=str(path),
            valid=False,
            checked_samples=0,
            missing_entries_count=0,
            duplicate_sample_ids_count=0,
            duplicate_paths_count=0,
            errors=[f"Failed to load manifest: {exc}"],
        )

    if not samples:
        errors.append("Manifest is empty (0 samples).")

    id_counts = Counter(s.sample_id for s in samples)
    path_counts = Counter(
        (s.relative_path, s.audio_archive or "", s.audio_member or "") for s in samples
    )
    dup_ids = sum(1 for c in id_counts.values() if c > 1)
    dup_paths = sum(1 for c in path_counts.values() if c > 1)
    if dup_ids:
        errors.append(f"Found {dup_ids} duplicate sample_id values.")
    if dup_paths:
        errors.append(f"Found {dup_paths} duplicate video+audio pair entries.")

    missing_entries = 0
    resolved_root = Path(dataset_root).expanduser().resolve() if dataset_root else None

    local_samples = [s for s in samples if s.storage_mode == StorageMode.LOCAL_FILE]
    remote_samples = [s for s in samples if s.storage_mode == StorageMode.REMOTE_HF_ZIP]

    if local_samples:
        if resolved_root is None or not resolved_root.is_dir():
            warnings.append("Local samples present but no valid dataset_root provided; skipped disk check.")
        else:
            for s in local_samples:
                if s.video_member and not (resolved_root / s.video_member).is_file():
                    missing_entries += 1
                if s.audio_member and not (resolved_root / s.audio_member).is_file():
                    missing_entries += 1
            if missing_entries:
                errors.append(f"{missing_entries} local file references are missing on disk.")

    if remote_samples and check_remote_index:
        cfg = data_config or DataConfig()
        client = remote_client or VCapAVRemoteClient(cfg.remote)
        member_sets: dict[str, set[str]] = {}
        archives_needed = {
            a for s in remote_samples for a in (s.video_archive, s.audio_archive) if a
        }
        for arc in sorted(archives_needed):
            members = client.list_archive_members(arc)
            member_sets[arc] = {m.filename for m in members}
        for s in remote_samples:
            if s.video_archive and s.video_member:
                if s.video_member not in member_sets.get(s.video_archive, set()):
                    missing_entries += 1
            if s.audio_archive and s.audio_member:
                if s.audio_member not in member_sets.get(s.audio_archive, set()):
                    missing_entries += 1
        if missing_entries:
            errors.append(f"{missing_entries} remote archive member references were not found in central directories.")

    split_leakage = False
    assigned_splits = [s for s in samples if s.split is not None]
    if assigned_splits:
        if len(assigned_splits) != len(samples):
            errors.append(f"Partial split assignment: {len(assigned_splits)}/{len(samples)} rows have a split.")
        else:
            audit = validate_splits(samples)
            if not audit.leakage_free:
                split_leakage = True
                errors.append("Cross-split group/source_id leakage detected.")
            warnings.extend(audit.warnings)

    details: dict[str, Any] = {
        "class_counts": dict(sorted(Counter(s.label.value for s in samples).items())),
        "storage_modes": dict(Counter(s.storage_mode.value for s in samples)),
    }

    return VerificationReport(
        target=str(path),
        valid=len(errors) == 0,
        checked_samples=len(samples),
        missing_entries_count=missing_entries,
        duplicate_sample_ids_count=dup_ids,
        duplicate_paths_count=dup_paths,
        split_leakage_detected=split_leakage,
        warnings=warnings,
        errors=errors,
        details=details,
    )


def verify_dataset_directory(
    dataset_root: Path | str | None = None,
    data_config: DataConfig | None = None,
    remote_client: VCapAVRemoteClient | None = None,
) -> VerificationReport:
    """Verify remote VCapAV repository or local dataset root before manifest generation."""
    inspection = inspect_dataset_structure(
        dataset_root=dataset_root,
        data_config=data_config,
        remote_client=remote_client,
    )
    errors: list[str] = []
    warnings = list(inspection.warnings)

    if not inspection.exists:
        errors.append(f"Dataset source unavailable: {inspection.location}")
    elif inspection.total_archives_or_files == 0:
        errors.append("No archives or media files discovered in VCapAV source.")

    return VerificationReport(
        target=inspection.location,
        valid=len(errors) == 0,
        checked_samples=inspection.unique_source_ids,
        missing_entries_count=0,
        duplicate_sample_ids_count=0,
        duplicate_paths_count=0,
        warnings=warnings,
        errors=errors,
        details={
            "inspection_mode": inspection.inspection_mode,
            "category_counts_estimated": inspection.category_counts_estimated,
            "remote_range_access_verified": inspection.remote_range_access_verified,
        },
    )
