"""Leakage-aware stratified group splitting for VCapAV manifests."""

from __future__ import annotations

import random
from collections import Counter, defaultdict

from deepshield.config import SplittingConfig
from deepshield.data.labels import VCapAVCategory
from deepshield.data.schema import (
    DatasetSample,
    GroupIdSource,
    SplitAuditReport,
    SplitName,
)
from deepshield.utils.logger import get_logger

logger = get_logger(__name__)

_FALLBACK_SOURCES = {
    GroupIdSource.FILENAME_STEM_FALLBACK,
    GroupIdSource.SAMPLE_ID_FALLBACK,
}
_SPLIT_ORDER = (SplitName.TRAIN, SplitName.VAL, SplitName.TEST)


def create_splits(
    samples: list[DatasetSample],
    config: SplittingConfig | None = None,
) -> tuple[list[DatasetSample], SplitAuditReport]:
    """Assign train/val/test splits without leaking `group_id` across partitions.

    Every genuine and manipulated derivative sharing the same `source_id` /
    `video_source_id` is assigned atomically to the same partition while matching
    target per-split category ratios.
    """
    cfg = config or SplittingConfig()
    if not samples:
        raise ValueError("Cannot create splits from an empty sample list.")

    fallback_samples = [s for s in samples if s.group_id_source in _FALLBACK_SOURCES]
    if fallback_samples and not cfg.allow_fallback_grouping:
        raise ValueError(
            f"{len(fallback_samples)} samples rely on fallback grouping "
            "(no video_source_id or source_id), and allow_fallback_grouping=False."
        )

    groups: dict[str, list[DatasetSample]] = defaultdict(list)
    for sample in samples:
        groups[sample.group_id].append(sample)

    if len(groups) < 3:
        raise ValueError(
            f"At least 3 distinct groups are required to form train/val/test splits, "
            f"found {len(groups)}."
        )

    classes = [c.value for c in VCapAVCategory]
    total_class_counts = Counter(s.label.value for s in samples)
    ratios = {
        SplitName.TRAIN: cfg.train_ratio,
        SplitName.VAL: cfg.val_ratio,
        SplitName.TEST: cfg.test_ratio,
    }

    target_counts: dict[SplitName, dict[str, float]] = {
        split: {cls: total_class_counts[cls] * ratios[split] for cls in classes}
        for split in _SPLIT_ORDER
    }
    target_totals: dict[SplitName, float] = {
        split: len(samples) * ratios[split] for split in _SPLIT_ORDER
    }

    rng = random.Random(cfg.seed)
    group_items = list(groups.items())
    rng.shuffle(group_items)

    def _group_sort_key(item: tuple[str, list[DatasetSample]]) -> tuple[float, int]:
        _, grp_samples = item
        grp_classes = Counter(s.label.value for s in grp_samples)
        rarest_freq = min(total_class_counts[c] for c in grp_classes)
        return (-1.0 / max(rarest_freq, 1), -len(grp_samples))

    group_items.sort(key=_group_sort_key)

    current_counts: dict[SplitName, Counter[str]] = {sp: Counter() for sp in _SPLIT_ORDER}
    current_totals: dict[SplitName, int] = {sp: 0 for sp in _SPLIT_ORDER}
    group_assignment: dict[str, SplitName] = {}

    for idx, (group_id, grp_samples) in enumerate(group_items):
        grp_class_counts = Counter(s.label.value for s in grp_samples)
        grp_size = len(grp_samples)

        empty_splits = [sp for sp in _SPLIT_ORDER if current_totals[sp] == 0]
        remaining_groups = len(group_items) - idx
        if empty_splits and remaining_groups <= len(empty_splits):
            chosen_split = empty_splits[-1]
        else:
            best_split = SplitName.TRAIN
            best_score = float("inf")

            for split in _SPLIT_ORDER:
                cls_delta = 0.0
                for cls in classes:
                    tgt = target_counts[split][cls]
                    if tgt <= 0 and grp_class_counts[cls] == 0:
                        continue
                    denom = max(tgt, 1.0)
                    cur_val = current_counts[split][cls]
                    new_val = cur_val + grp_class_counts[cls]
                    cls_delta += (((new_val - tgt) ** 2) - ((cur_val - tgt) ** 2)) / denom

                tot_tgt = max(target_totals[split], 1.0)
                cur_tot = current_totals[split]
                new_tot = cur_tot + grp_size
                tot_delta = (((new_tot - tot_tgt) ** 2) - ((cur_tot - tot_tgt) ** 2)) / tot_tgt

                score = cls_delta + 0.5 * tot_delta
                if score < best_score:
                    best_score = score
                    best_split = split

            chosen_split = best_split

        group_assignment[group_id] = chosen_split
        current_counts[chosen_split].update(grp_class_counts)
        current_totals[chosen_split] += grp_size

    split_samples = [
        sample.model_copy(update={"split": group_assignment[sample.group_id]})
        for sample in samples
    ]
    audit = validate_splits(split_samples)
    if fallback_samples:
        logger.warning(
            "%d/%d samples used fallback grouping; source-level leakage cannot be ruled out.",
            len(fallback_samples),
            len(samples),
        )
    return split_samples, audit


def validate_splits(samples: list[DatasetSample]) -> SplitAuditReport:
    """Audit split assignments for group and source-clip leakage."""
    unassigned = [s for s in samples if s.split is None]
    if unassigned:
        raise ValueError(f"{len(unassigned)} samples do not have a split assigned.")

    groups_by_split: dict[SplitName, set[str]] = defaultdict(set)
    sources_by_split: dict[SplitName, set[str]] = defaultdict(set)
    class_counts_by_split: dict[str, Counter[str]] = {sp.value: Counter() for sp in _SPLIT_ORDER}
    split_counts: Counter[str] = Counter()
    group_id_source_counts: Counter[str] = Counter()

    for sample in samples:
        assert sample.split is not None
        sp = sample.split
        split_counts[sp.value] += 1
        class_counts_by_split[sp.value][sample.label.value] += 1
        group_id_source_counts[sample.group_id_source.value] += 1
        groups_by_split[sp].add(sample.group_id)
        if sample.source_id:
            sources_by_split[sp].add(sample.source_id)

    def _pairwise_overlap(mapping: dict[SplitName, set[str]]) -> set[str]:
        overlaps: set[str] = set()
        splits = list(_SPLIT_ORDER)
        for i in range(len(splits)):
            for j in range(i + 1, len(splits)):
                overlaps |= mapping[splits[i]] & mapping[splits[j]]
        return overlaps

    overlapping_groups = _pairwise_overlap(groups_by_split)
    overlapping_sources = _pairwise_overlap(sources_by_split)
    leakage_free = len(overlapping_groups) == 0 and len(overlapping_sources) == 0

    limitations: list[str] = [
        "VCapAV does not distribute an official Hugging Face split CSV; splits are grouped deterministically by source clip / video ID."
    ]
    warnings: list[str] = []

    fallback_count = sum(
        count
        for src, count in group_id_source_counts.items()
        if src in {GroupIdSource.FILENAME_STEM_FALLBACK.value, GroupIdSource.SAMPLE_ID_FALLBACK.value}
    )
    if fallback_count > 0:
        limitations.append(
            f"{fallback_count}/{len(samples)} samples lacked source_id/video_source_id and used fallback grouping."
        )

    if not leakage_free:
        warnings.append(
            f"Leakage detected across splits: groups={len(overlapping_groups)}, source_ids={len(overlapping_sources)}."
        )
    for sp in _SPLIT_ORDER:
        if split_counts[sp.value] == 0:
            warnings.append(f"Split '{sp.value}' received 0 samples.")

    total = len(samples)
    ratios_actual = {
        sp.value: round(split_counts[sp.value] / total, 4) if total else 0.0
        for sp in _SPLIT_ORDER
    }

    return SplitAuditReport(
        total_samples=total,
        unique_groups=len({s.group_id for s in samples}),
        split_counts={sp.value: split_counts[sp.value] for sp in _SPLIT_ORDER},
        split_ratios_actual=ratios_actual,
        class_counts_by_split={
            sp.value: dict(sorted(class_counts_by_split[sp.value].items()))
            for sp in _SPLIT_ORDER
        },
        group_counts_by_split={sp.value: len(groups_by_split[sp]) for sp in _SPLIT_ORDER},
        group_id_source_counts=dict(sorted(group_id_source_counts.items())),
        overlapping_groups_count=len(overlapping_groups),
        overlapping_source_ids_count=len(overlapping_sources),
        leakage_free=leakage_free,
        limitations=limitations,
        warnings=warnings,
    )
