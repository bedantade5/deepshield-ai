"""VCapAV labels, schemas, remote access, manifests, splitting, and PyTorch datasets."""

from deepshield.data.dataset import (
    VCapAVMultimodalDataset,
    create_dataloader,
    multimodal_collate_fn,
)
from deepshield.data.labels import (
    CLASS_TO_ID,
    ID_TO_CLASS,
    VCapAVCategory,
    from_provenance,
    normalize_label,
    try_normalize_label,
)
from deepshield.data.manifest import (
    build_local_vcapav_manifest,
    build_manifest,
    build_vcapav_remote_manifest,
    inspect_dataset_structure,
    inspect_vcapav_remote,
    load_manifest,
    parse_video_source_id,
    samples_to_dataframe,
    save_manifest,
)
from deepshield.data.remote import (
    BoundedLocalCache,
    RemoteZipMember,
    VCapAVRemoteClient,
    resolve_hf_token,
)
from deepshield.data.schema import (
    DatasetInspectionReport,
    DatasetSample,
    GroupIdSource,
    ManifestSummary,
    RemoteArchiveSummary,
    SplitAuditReport,
    SplitName,
    StorageMode,
    VerificationReport,
)
from deepshield.data.splitting import create_splits, validate_splits
from deepshield.data.verify import verify_dataset_directory, verify_manifest

__all__ = [
    "BoundedLocalCache",
    "CLASS_TO_ID",
    "DatasetInspectionReport",
    "DatasetSample",
    "GroupIdSource",
    "ID_TO_CLASS",
    "ManifestSummary",
    "RemoteArchiveSummary",
    "RemoteZipMember",
    "SplitAuditReport",
    "SplitName",
    "StorageMode",
    "VCapAVCategory",
    "VCapAVMultimodalDataset",
    "VCapAVRemoteClient",
    "VerificationReport",
    "build_local_vcapav_manifest",
    "build_manifest",
    "build_vcapav_remote_manifest",
    "create_dataloader",
    "create_splits",
    "from_provenance",
    "inspect_dataset_structure",
    "inspect_vcapav_remote",
    "load_manifest",
    "multimodal_collate_fn",
    "normalize_label",
    "parse_video_source_id",
    "resolve_hf_token",
    "samples_to_dataframe",
    "save_manifest",
    "try_normalize_label",
    "validate_splits",
    "verify_dataset_directory",
    "verify_manifest",
]
