"""Within-VCapAV generalization experiments (withheld synthetic generators or sources)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from deepshield.config import SplittingConfig
from deepshield.data.labels import VCapAVCategory
from deepshield.data.schema import DatasetSample, SplitName
from deepshield.data.splitting import create_splits


def _sample_generators(sample: DatasetSample) -> list[str]:
    gens: list[str] = []
    for g in (sample.audio_generator, sample.video_generator):
        if g and g.lower() != "real":
            gens.append(g)
    return gens


def prepare_generator_holdout_splits(
    samples: list[DatasetSample],
    holdout_generator: str | None = None,
    seed: int = 42,
) -> tuple[list[DatasetSample] | None, dict[str, Any]]:
    """Construct a generator-holdout split with zero source-group leakage across splits.

    Note: VCapAV is the sole primary dataset; this evaluates intra-dataset
    cross-generator generalization, never external-dataset generalization.
    """
    gen_counts: Counter[str] = Counter()
    for s in samples:
        if s.label != VCapAVCategory.BONAFIDE:
            for g in _sample_generators(s):
                gen_counts[g] += 1

    if len(gen_counts) < 2:
        return None, {
            "eligible": False,
            "reason": (
                "Insufficient distinct synthetic generator metadata to run generator-holdout "
                f"generalization (observed generators: {dict(gen_counts)})."
            ),
            "scope_note": "VCapAV only; no external dataset evaluated.",
        }

    target_gen = holdout_generator
    if target_gen is None:
        ordered = [g for g, _ in gen_counts.most_common()]
        target_gen = ordered[1]

    if target_gen not in gen_counts:
        return None, {
            "eligible": False,
            "reason": f"Requested holdout_generator {target_gen!r} not found in metadata ({list(gen_counts.keys())}).",
            "scope_note": "VCapAV only; no external dataset evaluated.",
        }

    # Partition source groups first so no source_id leaks between train/val and held-out test,
    # even when multiple generators synthesize clips from the same underlying VGGSound source_ids.
    split_cfg = SplittingConfig(train_ratio=0.75, val_ratio=0.1, test_ratio=0.15, seed=seed)
    base_assigned, _ = create_splits(samples, config=split_cfg)

    final_samples: list[DatasetSample] = []
    for s in base_assigned:
        has_target = target_gen in _sample_generators(s)
        if s.split == SplitName.TEST:
            # Keep target-generator synthetics + bonafide in test; drop seen-generator synthetics.
            if has_target or s.label == VCapAVCategory.BONAFIDE:
                final_samples.append(s)
        else:
            # Keep only non-target generators + bonafide in train/val.
            if not has_target:
                final_samples.append(s)

    train_groups = {s.group_id for s in final_samples if s.split == SplitName.TRAIN}
    val_groups = {s.group_id for s in final_samples if s.split == SplitName.VAL}
    test_synth = [
        s for s in final_samples if s.split == SplitName.TEST and s.label != VCapAVCategory.BONAFIDE
    ]
    test_bonafide = [
        s for s in final_samples if s.split == SplitName.TEST and s.label == VCapAVCategory.BONAFIDE
    ]

    if len(train_groups) < 2 or len(val_groups) < 1 or len(test_synth) == 0:
        return None, {
            "eligible": False,
            "reason": "Too few non-overlapping source groups remain after generator holdout partitioning.",
            "scope_note": "VCapAV only; no external dataset evaluated.",
        }

    train_gens = sorted(
        {
            g
            for s in final_samples
            if s.split == SplitName.TRAIN
            for g in _sample_generators(s)
        }
    )
    info = {
        "eligible": True,
        "holdout_generator": target_gen,
        "train_generators": train_gens,
        "test_synthetic_count": len(test_synth),
        "test_bonafide_count": len(test_bonafide),
        "scope_note": "Within-VCapAV generator-holdout generalization only (not external-dataset generalization).",
    }
    return final_samples, info


# Backward-compatible alias if older callers invoke by previous name
prepare_method_holdout_splits = prepare_generator_holdout_splits


def save_generalization_report(
    report: dict[str, Any],
    output_path: Path | str,
) -> Path:
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out
