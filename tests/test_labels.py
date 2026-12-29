"""Unit tests for five-category VCapAV labels, provenance mapping, and normalization."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from deepshield.data.labels import (  # noqa: E402
    CLASS_TO_ID,
    ID_TO_CLASS,
    VCapAVCategory,
    from_provenance,
    normalize_label,
    try_normalize_label,
)


class TestVCapAVLabels(unittest.TestCase):
    def test_class_ids_and_bijection(self) -> None:
        self.assertEqual(len(CLASS_TO_ID), 5)
        self.assertEqual(len(ID_TO_CLASS), 5)
        for cls, idx in CLASS_TO_ID.items():
            self.assertEqual(ID_TO_CLASS[idx], cls)
            self.assertEqual(cls.class_id, idx)

    def test_modality_flags_and_properties(self) -> None:
        self.assertFalse(VCapAVCategory.BONAFIDE.video_is_synthetic)
        self.assertFalse(VCapAVCategory.BONAFIDE.audio_is_synthetic)
        self.assertFalse(VCapAVCategory.BONAFIDE.is_synthetic)
        self.assertEqual(VCapAVCategory.BONAFIDE.binary_label, 0)
        self.assertEqual(VCapAVCategory.BONAFIDE.authenticity, "bonafide")

        self.assertFalse(VCapAVCategory.SYNTHETIC_AUDIO_T2A.video_is_synthetic)
        self.assertTrue(VCapAVCategory.SYNTHETIC_AUDIO_T2A.audio_is_synthetic)
        self.assertTrue(VCapAVCategory.SYNTHETIC_AUDIO_T2A.is_synthetic)

        self.assertFalse(VCapAVCategory.SYNTHETIC_AUDIO_V2A.video_is_synthetic)
        self.assertTrue(VCapAVCategory.SYNTHETIC_AUDIO_V2A.audio_is_synthetic)

        self.assertTrue(VCapAVCategory.SYNTHETIC_VIDEO_T2V.video_is_synthetic)
        self.assertFalse(VCapAVCategory.SYNTHETIC_VIDEO_T2V.audio_is_synthetic)

        self.assertTrue(VCapAVCategory.SYNTHETIC_AV.video_is_synthetic)
        self.assertTrue(VCapAVCategory.SYNTHETIC_AV.audio_is_synthetic)
        self.assertEqual(VCapAVCategory.SYNTHETIC_AV.visual_label, 1)
        self.assertEqual(VCapAVCategory.SYNTHETIC_AV.audio_label, 1)
        self.assertEqual(VCapAVCategory.SYNTHETIC_AV.binary_label, 1)
        self.assertEqual(VCapAVCategory.SYNTHETIC_AV.authenticity, "spoof")

    def test_from_provenance_and_flags(self) -> None:
        self.assertEqual(from_provenance(False, False), VCapAVCategory.BONAFIDE)
        self.assertEqual(
            from_provenance(False, True, audio_paradigm="T2A"),
            VCapAVCategory.SYNTHETIC_AUDIO_T2A,
        )
        self.assertEqual(
            from_provenance(False, True, audio_paradigm="V2A"),
            VCapAVCategory.SYNTHETIC_AUDIO_V2A,
        )
        self.assertEqual(from_provenance(True, False), VCapAVCategory.SYNTHETIC_VIDEO_T2V)
        self.assertEqual(from_provenance(True, True), VCapAVCategory.SYNTHETIC_AV)

    def test_normalize_label_variants(self) -> None:
        cases = [
            ("BONAFIDE", VCapAVCategory.BONAFIDE),
            ("real", VCapAVCategory.BONAFIDE),
            ("SYNTHETIC_AUDIO_T2A", VCapAVCategory.SYNTHETIC_AUDIO_T2A),
            ("t2a", VCapAVCategory.SYNTHETIC_AUDIO_T2A),
            ("audioLDM1", VCapAVCategory.SYNTHETIC_AUDIO_T2A),
            ("SYNTHETIC_AUDIO_V2A", VCapAVCategory.SYNTHETIC_AUDIO_V2A),
            ("v2a_mapper", VCapAVCategory.SYNTHETIC_AUDIO_V2A),
            ("SYNTHETIC_VIDEO_T2V", VCapAVCategory.SYNTHETIC_VIDEO_T2V),
            ("t2v_kling", VCapAVCategory.SYNTHETIC_VIDEO_T2V),
            ("SYNTHETIC_AV", VCapAVCategory.SYNTHETIC_AV),
            ("v2a_mlp_kling", VCapAVCategory.SYNTHETIC_AV),
            (0, VCapAVCategory.BONAFIDE),
            (1, VCapAVCategory.SYNTHETIC_AUDIO_T2A),
            (2, VCapAVCategory.SYNTHETIC_AUDIO_V2A),
            (3, VCapAVCategory.SYNTHETIC_VIDEO_T2V),
            (4, VCapAVCategory.SYNTHETIC_AV),
        ]
        for raw, expected in cases:
            self.assertEqual(normalize_label(raw), expected)

    def test_normalize_label_custom_alias_and_invalid_inputs(self) -> None:
        aliases = {"custom_env_spoof": "SYNTHETIC_AUDIO_V2A"}
        self.assertEqual(
            normalize_label("custom_env_spoof", extra_aliases=aliases),
            VCapAVCategory.SYNTHETIC_AUDIO_V2A,
        )
        for bad in ("", "   ", "unknown_class", "deepfake", 99, -1, True):
            with self.assertRaises(ValueError):
                normalize_label(bad)
        self.assertIsNone(try_normalize_label("unknown_class"))
        self.assertIsNone(try_normalize_label(None))


if __name__ == "__main__":
    unittest.main()
