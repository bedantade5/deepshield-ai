"""VCapAV manipulation categories, binary authenticity mapping, and label normalization."""

from __future__ import annotations

import re
from collections.abc import Mapping
from enum import Enum


class VCapAVCategory(str, Enum):
    """Canonical manipulation categories grounded in VCapAV's archive structure."""

    BONAFIDE = "BONAFIDE"
    SYNTHETIC_AUDIO_T2A = "SYNTHETIC_AUDIO_T2A"
    SYNTHETIC_AUDIO_V2A = "SYNTHETIC_AUDIO_V2A"
    SYNTHETIC_VIDEO_T2V = "SYNTHETIC_VIDEO_T2V"
    SYNTHETIC_AV = "SYNTHETIC_AV"

    @property
    def class_id(self) -> int:
        """Return integer class index (0..4)."""
        return CLASS_TO_ID[self]

    @property
    def video_is_synthetic(self) -> bool:
        """Return True when the visual stream is synthetically generated (T2V)."""
        return self in (
            VCapAVCategory.SYNTHETIC_VIDEO_T2V,
            VCapAVCategory.SYNTHETIC_AV,
        )

    @property
    def audio_is_synthetic(self) -> bool:
        """Return True when the environmental audio stream is synthetic (T2A or V2A)."""
        return self in (
            VCapAVCategory.SYNTHETIC_AUDIO_T2A,
            VCapAVCategory.SYNTHETIC_AUDIO_V2A,
            VCapAVCategory.SYNTHETIC_AV,
        )

    @property
    def is_synthetic(self) -> bool:
        """Return True for any manipulated/synthetic category (`spoof`)."""
        return self is not VCapAVCategory.BONAFIDE

    @property
    def visual_label(self) -> int:
        """Binary visual authenticity target (0=real, 1=synthetic)."""
        return int(self.video_is_synthetic)

    @property
    def audio_label(self) -> int:
        """Binary audio authenticity target (0=real, 1=synthetic)."""
        return int(self.audio_is_synthetic)

    @property
    def binary_label(self) -> int:
        """Overall binary authenticity target (0=bonafide, 1=spoof)."""
        return int(self.is_synthetic)

    @property
    def authenticity(self) -> str:
        """VCapAV binary protocol label (`bonafide` or `spoof`)."""
        return "spoof" if self.is_synthetic else "bonafide"

    @property
    def description(self) -> str:
        """Human-readable description of the VCapAV manipulation category."""
        return _CLASS_DESCRIPTIONS[self]


CLASS_TO_ID: dict[VCapAVCategory, int] = {
    VCapAVCategory.BONAFIDE: 0,
    VCapAVCategory.SYNTHETIC_AUDIO_T2A: 1,
    VCapAVCategory.SYNTHETIC_AUDIO_V2A: 2,
    VCapAVCategory.SYNTHETIC_VIDEO_T2V: 3,
    VCapAVCategory.SYNTHETIC_AV: 4,
}

ID_TO_CLASS: dict[int, VCapAVCategory] = {
    idx: label for label, idx in CLASS_TO_ID.items()
}

_CLASS_DESCRIPTIONS: dict[VCapAVCategory, str] = {
    VCapAVCategory.BONAFIDE: "Genuine video and genuine environmental audio (VGGSound)",
    VCapAVCategory.SYNTHETIC_AUDIO_T2A: "Genuine video with Text-to-Audio synthetic sound (AudioLDM1/2, AudioCraft)",
    VCapAVCategory.SYNTHETIC_AUDIO_V2A: "Genuine video with Video-to-Audio synthetic sound (V2A-Mapper, V2A-MLP)",
    VCapAVCategory.SYNTHETIC_VIDEO_T2V: "Synthetic Text-to-Video visual scene (Kling) with genuine audio",
    VCapAVCategory.SYNTHETIC_AV: "Synthetic visual scene (Kling) with synthetic environmental audio",
}


def _canonical_token(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"([a-z])([A-Z])", r"\1_\2", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", cleaned)
    return cleaned.strip("_").upper()


_DEFAULT_TOKEN_MAP: dict[str, VCapAVCategory] = {
    "BONAFIDE": VCapAVCategory.BONAFIDE,
    "GENUINE": VCapAVCategory.BONAFIDE,
    "REAL": VCapAVCategory.BONAFIDE,
    "REAL_AV": VCapAVCategory.BONAFIDE,
    "VGGSOUND": VCapAVCategory.BONAFIDE,
    "0": VCapAVCategory.BONAFIDE,
    "SYNTHETIC_AUDIO_T2A": VCapAVCategory.SYNTHETIC_AUDIO_T2A,
    "T2A": VCapAVCategory.SYNTHETIC_AUDIO_T2A,
    "TTA": VCapAVCategory.SYNTHETIC_AUDIO_T2A,
    "AUDIOLDM1": VCapAVCategory.SYNTHETIC_AUDIO_T2A,
    "AUDIO_LDM1": VCapAVCategory.SYNTHETIC_AUDIO_T2A,
    "AUDIOLDM2": VCapAVCategory.SYNTHETIC_AUDIO_T2A,
    "AUDIO_LDM2": VCapAVCategory.SYNTHETIC_AUDIO_T2A,
    "AUDIOCRAFT": VCapAVCategory.SYNTHETIC_AUDIO_T2A,
    "1": VCapAVCategory.SYNTHETIC_AUDIO_T2A,
    "SYNTHETIC_AUDIO_V2A": VCapAVCategory.SYNTHETIC_AUDIO_V2A,
    "V2A": VCapAVCategory.SYNTHETIC_AUDIO_V2A,
    "V2A_MAPPER": VCapAVCategory.SYNTHETIC_AUDIO_V2A,
    "V2A_MLP": VCapAVCategory.SYNTHETIC_AUDIO_V2A,
    "2": VCapAVCategory.SYNTHETIC_AUDIO_V2A,
    "SYNTHETIC_VIDEO_T2V": VCapAVCategory.SYNTHETIC_VIDEO_T2V,
    "T2V": VCapAVCategory.SYNTHETIC_VIDEO_T2V,
    "TTV": VCapAVCategory.SYNTHETIC_VIDEO_T2V,
    "KLING": VCapAVCategory.SYNTHETIC_VIDEO_T2V,
    "T2V_KLING": VCapAVCategory.SYNTHETIC_VIDEO_T2V,
    "3": VCapAVCategory.SYNTHETIC_VIDEO_T2V,
    "SYNTHETIC_AV": VCapAVCategory.SYNTHETIC_AV,
    "V2A_MLP_KLING": VCapAVCategory.SYNTHETIC_AV,
    "SYNTHETIC_BOTH": VCapAVCategory.SYNTHETIC_AV,
    "4": VCapAVCategory.SYNTHETIC_AV,
}


def from_provenance(
    video_is_synthetic: bool,
    audio_is_synthetic: bool,
    audio_paradigm: str | None = None,
) -> VCapAVCategory:
    """Resolve `VCapAVCategory` from modality manipulation flags and audio paradigm."""
    if not video_is_synthetic and not audio_is_synthetic:
        return VCapAVCategory.BONAFIDE
    if video_is_synthetic and audio_is_synthetic:
        return VCapAVCategory.SYNTHETIC_AV
    if video_is_synthetic and not audio_is_synthetic:
        return VCapAVCategory.SYNTHETIC_VIDEO_T2V
    # Genuine video + synthetic audio: distinguish T2A vs V2A
    paradigm = (audio_paradigm or "").strip().upper()
    if paradigm in {"V2A", "VIDEO_TO_AUDIO"}:
        return VCapAVCategory.SYNTHETIC_AUDIO_V2A
    return VCapAVCategory.SYNTHETIC_AUDIO_T2A


def normalize_label(
    raw_value: str | int | VCapAVCategory,
    extra_aliases: Mapping[str, str] | None = None,
) -> VCapAVCategory:
    """Convert an integer ID, protocol token, or archive tag into `VCapAVCategory`."""
    if isinstance(raw_value, VCapAVCategory):
        return raw_value
    if isinstance(raw_value, bool):
        raise ValueError(f"Boolean value {raw_value!r} is not a valid VCapAV label.")
    if isinstance(raw_value, int):
        if raw_value in ID_TO_CLASS:
            return ID_TO_CLASS[raw_value]
        raise ValueError(f"Unknown integer label ID: {raw_value}. Expected one of 0..4.")

    text = str(raw_value).strip()
    if not text:
        raise ValueError("Cannot normalize an empty label string.")

    if extra_aliases:
        for alias_key, target_value in extra_aliases.items():
            if text.lower() == alias_key.strip().lower():
                return normalize_label(target_value)

    token = _canonical_token(text)
    if token in _DEFAULT_TOKEN_MAP:
        return _DEFAULT_TOKEN_MAP[token]

    raise ValueError(
        f"Unrecognized VCapAV category {raw_value!r} (normalized token: {token!r})."
    )


def try_normalize_label(
    raw_value: str | int | VCapAVCategory | None,
    extra_aliases: Mapping[str, str] | None = None,
) -> VCapAVCategory | None:
    """Attempt label normalization, returning None instead of raising on unknown values."""
    if raw_value is None:
        return None
    try:
        return normalize_label(raw_value, extra_aliases=extra_aliases)
    except ValueError:
        return None
