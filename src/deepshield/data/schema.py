"""Standard Pydantic schemas for VCapAV samples, remote inspection, verification, and splits."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator

from deepshield.data.labels import VCapAVCategory


class SplitName(str, Enum):
    """Dataset partition names."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class StorageMode(str, Enum):
    """Indicates whether media streams live in remote HF ZIP archives or local files."""

    REMOTE_HF_ZIP = "remote_hf_zip"
    LOCAL_FILE = "local_file"


class GroupIdSource(str, Enum):
    """Tracks where `group_id` originated for leakage-audit transparency."""

    VIDEO_SOURCE_ID = "video_source_id"
    SOURCE_ID = "source_id"
    FILENAME_STEM_FALLBACK = "filename_stem_fallback"
    SAMPLE_ID_FALLBACK = "sample_id_fallback"


class DatasetSample(BaseModel):
    """Standardized sample record in a DeepShield AI VCapAV dataset manifest."""

    sample_id: str = Field(..., min_length=1)
    relative_path: str = Field(..., min_length=1)
    storage_mode: StorageMode = StorageMode.REMOTE_HF_ZIP
    source_id: str | None = None
    video_source_id: str | None = None
    video_archive: str | None = None
    video_member: str | None = None
    audio_archive: str | None = None
    audio_member: str | None = None
    label: VCapAVCategory
    label_id: int = Field(..., ge=0, le=4)
    video_is_synthetic: bool
    audio_is_synthetic: bool
    is_synthetic: bool
    authenticity: str
    generation_paradigm: str = "real"
    video_generator: str = "real"
    audio_generator: str = "real"
    source_category: str = Field(..., min_length=1)
    label_source: str = Field(..., min_length=1)
    group_id: str = Field(..., min_length=1)
    group_id_source: GroupIdSource
    split: SplitName | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _validate_consistency(self) -> DatasetSample:
        if self.label_id != self.label.class_id:
            raise ValueError(
                f"Inconsistent label_id={self.label_id} for label={self.label.value} "
                f"(expected {self.label.class_id})."
            )
        if self.video_is_synthetic != self.label.video_is_synthetic:
            raise ValueError("Inconsistent video_is_synthetic flag for label.")
        if self.audio_is_synthetic != self.label.audio_is_synthetic:
            raise ValueError("Inconsistent audio_is_synthetic flag for label.")
        if self.is_synthetic != self.label.is_synthetic:
            raise ValueError("Inconsistent is_synthetic flag for label.")
        if self.authenticity != self.label.authenticity:
            raise ValueError("Inconsistent authenticity string for label.")
        return self


class RemoteArchiveSummary(BaseModel):
    """Inspection summary for a single VCapAV archive on Hugging Face Hub."""

    archive_key: str
    archive_path: str
    modality: str
    category: str
    generator: str
    paradigm: str
    size_bytes: int | None = None
    member_count: int = Field(default=0, ge=0)
    sample_members: list[str] = Field(default_factory=list)
    error: str | None = None


class DatasetInspectionReport(BaseModel):
    """Structural report produced by inspecting remote or local VCapAV contents."""

    dataset_name: str = "VCapAV"
    inspection_mode: str  # "remote_hf" or "local"
    location: str
    exists: bool
    total_archives_or_files: int = Field(default=0, ge=0)
    archives: list[RemoteArchiveSummary] = Field(default_factory=list)
    unique_source_ids: int = Field(default=0, ge=0)
    kling_overlap_count: int = Field(default=0, ge=0)
    category_counts_estimated: dict[str, int] = Field(default_factory=dict)
    remote_range_access_verified: bool = False
    warnings: list[str] = Field(default_factory=list)


class ManifestSummary(BaseModel):
    """Summary statistics produced after building a VCapAV manifest."""

    dataset_source: str
    manifest_path: str
    storage_mode: str
    included_samples: int = Field(ge=0)
    unique_source_ids: int = Field(ge=0)
    class_counts: dict[str, int] = Field(default_factory=dict)
    generator_counts: dict[str, int] = Field(default_factory=dict)
    group_id_source_counts: dict[str, int] = Field(default_factory=dict)
    missing_source_id_count: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)


class SplitAuditReport(BaseModel):
    """Audit report for leakage-aware dataset splits."""

    total_samples: int = Field(ge=0)
    unique_groups: int = Field(ge=0)
    split_counts: dict[str, int] = Field(default_factory=dict)
    split_ratios_actual: dict[str, float] = Field(default_factory=dict)
    class_counts_by_split: dict[str, dict[str, int]] = Field(default_factory=dict)
    group_counts_by_split: dict[str, int] = Field(default_factory=dict)
    group_id_source_counts: dict[str, int] = Field(default_factory=dict)
    overlapping_groups_count: int = Field(ge=0)
    overlapping_source_ids_count: int = Field(ge=0)
    leakage_free: bool
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class VerificationReport(BaseModel):
    """Dataset or manifest verification report."""

    target: str
    valid: bool
    checked_samples: int = Field(ge=0)
    missing_entries_count: int = Field(ge=0)
    duplicate_sample_ids_count: int = Field(ge=0)
    duplicate_paths_count: int = Field(ge=0)
    split_leakage_detected: bool = False
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
