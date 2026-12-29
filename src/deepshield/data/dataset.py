"""PyTorch Dataset and DataLoader implementations for cached VCapAV features."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from deepshield.config import PreprocessingConfig
from deepshield.data.manifest import load_manifest
from deepshield.data.remote import VCapAVRemoteClient
from deepshield.data.schema import DatasetSample, SplitName, StorageMode
from deepshield.preprocessing.audio import extract_audio_features
from deepshield.preprocessing.cache import (
    ProcessedSample,
    load_processed_sample,
    sample_cache_path,
)
from deepshield.utils.logger import get_logger

logger = get_logger(__name__)

ModalityMode = Literal["visual", "audio", "audiovisual"]


def _pad_or_trim_1d(arr: np.ndarray, target_len: int, pad_value: Any = 0) -> tuple[np.ndarray, np.ndarray]:
    cur_len = int(arr.shape[0])
    out_shape = (target_len, *arr.shape[1:])
    out = np.full(out_shape, pad_value, dtype=arr.dtype)
    mask = np.zeros((target_len,), dtype=bool)
    copy_len = min(cur_len, target_len)
    if copy_len > 0:
        out[:copy_len] = arr[:copy_len]
        mask[:copy_len] = True
    return out, mask


def _pad_or_trim_mel(
    log_mel: np.ndarray,
    n_mels: int,
    target_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros((n_mels, target_frames), dtype=np.float32)
    mask = np.zeros((target_frames,), dtype=bool)
    if log_mel.size > 0 and log_mel.shape[0] == n_mels:
        copy_t = min(int(log_mel.shape[1]), target_frames)
        if copy_t > 0:
            out[:, :copy_t] = log_mel[:, :copy_t]
            mask[:copy_t] = True
    return out[None, :, :], mask


class VCapAVMultimodalDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset serving standardized cached VCapAV scene and environmental audio tensors."""

    def __init__(
        self,
        samples: list[DatasetSample],
        cache_root: Path | str,
        preprocessing_config: PreprocessingConfig | None = None,
        split: SplitName | str | None = None,
        modality: ModalityMode = "audiovisual",
        skip_missing_cache: bool = True,
        drop_invalid: bool = True,
        require_audio: bool = False,
        include_waveform: bool = False,
        dataset_root: Path | str | None = None,
        remote_client: VCapAVRemoteClient | None = None,
    ) -> None:
        if modality not in ("visual", "audio", "audiovisual"):
            raise ValueError(f"Unsupported modality {modality!r}.")

        self.cfg = preprocessing_config or PreprocessingConfig()
        self.cache_root = Path(cache_root).expanduser().resolve()
        self.modality: ModalityMode = modality
        self.drop_invalid = drop_invalid
        self.include_waveform = include_waveform
        self.dataset_root = Path(dataset_root).expanduser().resolve() if dataset_root else None
        self.remote_client = remote_client
        self.max_audio_samples = int(
            round(self.cfg.audio.max_duration_sec * self.cfg.audio.sample_rate)
        )

        target_split = SplitName(split) if isinstance(split, str) else split
        self.split_filter = target_split

        filtered: list[DatasetSample] = []
        for s in samples:
            if target_split is not None and s.split != target_split:
                continue
            cache_file = sample_cache_path(self.cache_root, s.sample_id)
            if skip_missing_cache and not cache_file.is_file():
                continue
            if cache_file.is_file() and (drop_invalid or require_audio):
                try:
                    cached = load_processed_sample(cache_file)
                except Exception as exc:
                    logger.warning("Skipping corrupt cache %s: %s", cache_file, exc)
                    continue
                if drop_invalid and not cached.valid:
                    continue
                if require_audio and not cached.audio_available:
                    continue
            filtered.append(s)

        self.samples = filtered
        self.max_video_frames = self.cfg.video.max_frames_per_video
        self.max_mel_frames = (
            int(
                math.ceil(
                    self.cfg.audio.max_duration_sec
                    * self.cfg.audio.sample_rate
                    / float(self.cfg.audio.hop_length)
                )
            )
            + 1
        )
        self.max_windows = self.cfg.synchronization.max_windows
        self.expected_win_frames = max(
            1, int(round(self.cfg.synchronization.window_sec * self.cfg.video.target_fps))
        )

    @classmethod
    def from_manifest(
        cls,
        manifest_path: Path | str,
        cache_root: Path | str,
        preprocessing_config: PreprocessingConfig | None = None,
        split: SplitName | str | None = None,
        modality: ModalityMode = "audiovisual",
        skip_missing_cache: bool = True,
        drop_invalid: bool = True,
        require_audio: bool = False,
        include_waveform: bool = False,
        dataset_root: Path | str | None = None,
        remote_client: VCapAVRemoteClient | None = None,
    ) -> VCapAVMultimodalDataset:
        samples = load_manifest(manifest_path)
        return cls(
            samples=samples,
            cache_root=cache_root,
            preprocessing_config=preprocessing_config,
            split=split,
            modality=modality,
            skip_missing_cache=skip_missing_cache,
            drop_invalid=drop_invalid,
            require_audio=require_audio,
            include_waveform=include_waveform,
            dataset_root=dataset_root,
            remote_client=remote_client,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _empty_item(self, sample: DatasetSample) -> dict[str, Any]:
        scene_w, scene_h = self.cfg.video.frame_size
        item: dict[str, Any] = {
            "sample_id": sample.sample_id,
            "relative_path": sample.relative_path,
            "split": sample.split.value if sample.split else "unassigned",
            "label": torch.tensor(sample.label_id, dtype=torch.int64),
            "visual_label": torch.tensor(int(sample.video_is_synthetic), dtype=torch.int64),
            "audio_label": torch.tensor(int(sample.audio_is_synthetic), dtype=torch.int64),
            "binary_label": torch.tensor(int(sample.is_synthetic), dtype=torch.int64),
            "quality_vector": torch.zeros((8,), dtype=torch.float32),
            "sample_valid": torch.tensor(False, dtype=torch.bool),
        }
        if self.modality in ("visual", "audiovisual"):
            item.update(
                {
                    "scene_frames": torch.zeros((self.max_video_frames, 3, scene_h, scene_w), dtype=torch.float32),
                    "visual_mask": torch.zeros((self.max_video_frames,), dtype=torch.bool),
                    "visual_available": torch.tensor(False, dtype=torch.bool),
                }
            )
        if self.modality in ("audio", "audiovisual"):
            item.update(
                {
                    "log_mel": torch.zeros((1, self.cfg.audio.n_mels, self.max_mel_frames), dtype=torch.float32),
                    "audio_mask": torch.zeros((self.max_mel_frames,), dtype=torch.bool),
                    "audio_available": torch.tensor(False, dtype=torch.bool),
                }
            )
            if self.include_waveform:
                item["waveform"] = torch.zeros((self.max_audio_samples,), dtype=torch.float32)
                item["waveform_mask"] = torch.zeros((self.max_audio_samples,), dtype=torch.bool)
        if self.modality == "audiovisual":
            item.update(
                {
                    "window_timestamps_sec": torch.zeros((self.max_windows, 2), dtype=torch.float32),
                    "window_frame_indices": torch.full(
                        (self.max_windows, self.expected_win_frames), -1, dtype=torch.int64
                    ),
                    "window_mel_bounds": torch.zeros((self.max_windows, 2), dtype=torch.int64),
                    "window_valid_mask": torch.zeros((self.max_windows,), dtype=torch.bool),
                }
            )
        return item

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        cache_file = sample_cache_path(self.cache_root, sample.sample_id)

        try:
            processed: ProcessedSample = load_processed_sample(cache_file)
        except Exception as exc:
            logger.warning("Failed to load cache for %s (%s); returning invalid placeholder.", sample.sample_id, exc)
            return self._empty_item(sample)

        if not processed.valid and self.drop_invalid:
            return self._empty_item(sample)

        item: dict[str, Any] = {
            "sample_id": sample.sample_id,
            "relative_path": sample.relative_path,
            "split": sample.split.value if sample.split else "unassigned",
            "label": torch.tensor(sample.label_id, dtype=torch.int64),
            "visual_label": torch.tensor(int(sample.video_is_synthetic), dtype=torch.int64),
            "audio_label": torch.tensor(int(sample.audio_is_synthetic), dtype=torch.int64),
            "binary_label": torch.tensor(int(sample.is_synthetic), dtype=torch.int64),
            "quality_vector": torch.from_numpy(processed.quality.to_feature_vector()),
            "sample_valid": torch.tensor(processed.valid, dtype=torch.bool),
        }

        if self.modality in ("visual", "audiovisual"):
            scene_w, scene_h = self.cfg.video.frame_size
            if processed.scene_frames.size > 0:
                scenes_arr, visual_mask = _pad_or_trim_1d(processed.scene_frames, self.max_video_frames)
            else:
                scenes_arr = np.zeros((self.max_video_frames, scene_h, scene_w, 3), dtype=np.uint8)
                visual_mask = np.zeros((self.max_video_frames,), dtype=bool)

            scene_tensor = torch.from_numpy(scenes_arr).permute(0, 3, 1, 2).float() / 255.0
            item.update(
                {
                    "scene_frames": scene_tensor,
                    "visual_mask": torch.from_numpy(visual_mask),
                    "visual_available": torch.tensor(bool(np.any(visual_mask)), dtype=torch.bool),
                }
            )

        if self.modality in ("audio", "audiovisual"):
            mel_arr, audio_mask = _pad_or_trim_mel(
                processed.log_mel,
                n_mels=self.cfg.audio.n_mels,
                target_frames=self.max_mel_frames,
            )
            item.update(
                {
                    "log_mel": torch.from_numpy(mel_arr),
                    "audio_mask": torch.from_numpy(audio_mask),
                    "audio_available": torch.tensor(bool(processed.audio_available), dtype=torch.bool),
                }
            )
            if self.include_waveform:
                wf_arr = np.zeros((0,), dtype=np.float32)
                if processed.audio_available:
                    aud_path: Path | None = None
                    if sample.storage_mode == StorageMode.REMOTE_HF_ZIP and self.remote_client is not None:
                        if sample.audio_archive and sample.audio_member:
                            aud_path = self.remote_client.fetch_member(sample.audio_archive, sample.audio_member)
                    elif self.dataset_root is not None:
                        rel_a = sample.audio_member or sample.video_member or sample.relative_path
                        aud_path = self.dataset_root / rel_a
                    if aud_path is not None and aud_path.is_file():
                        wf_arr = extract_audio_features(aud_path, config=self.cfg.audio).waveform
                padded_wf, wf_mask = _pad_or_trim_1d(wf_arr, self.max_audio_samples, pad_value=0.0)
                item["waveform"] = torch.from_numpy(padded_wf)
                item["waveform_mask"] = torch.from_numpy(wf_mask)

        if self.modality == "audiovisual":
            win_ts, _ = _pad_or_trim_1d(processed.window_timestamps_sec.astype(np.float32), self.max_windows)
            win_mel, _ = _pad_or_trim_1d(processed.window_mel_bounds, self.max_windows)
            win_valid, _ = _pad_or_trim_1d(processed.window_valid_mask, self.max_windows, pad_value=False)

            raw_idx = processed.window_frame_indices
            win_idx = np.full((self.max_windows, self.expected_win_frames), -1, dtype=np.int64)
            if raw_idx.size > 0:
                w_copy = min(raw_idx.shape[0], self.max_windows)
                l_copy = min(raw_idx.shape[1], self.expected_win_frames)
                win_idx[:w_copy, :l_copy] = raw_idx[:w_copy, :l_copy]

            item.update(
                {
                    "window_timestamps_sec": torch.from_numpy(win_ts),
                    "window_frame_indices": torch.from_numpy(win_idx),
                    "window_mel_bounds": torch.from_numpy(win_mel),
                    "window_valid_mask": torch.from_numpy(win_valid),
                }
            )

        return item


def multimodal_collate_fn(
    batch: list[dict[str, Any]],
    drop_invalid_in_batch: bool = True,
) -> dict[str, Any]:
    if not batch:
        raise ValueError("Cannot collate an empty batch.")

    selected = batch
    if drop_invalid_in_batch:
        valid_only = [item for item in batch if bool(item["sample_valid"].item())]
        if valid_only:
            selected = valid_only

    collated: dict[str, Any] = {}
    for key in selected[0].keys():
        first_val = selected[0][key]
        if isinstance(first_val, torch.Tensor):
            collated[key] = torch.stack([item[key] for item in selected], dim=0)
        else:
            collated[key] = [item[key] for item in selected]
    return collated


def create_dataloader(
    dataset: VCapAVMultimodalDataset,
    batch_size: int = 8,
    shuffle: bool | None = None,
    num_workers: int = 0,
    drop_last: bool = False,
    pin_memory: bool = False,
    drop_invalid_in_batch: bool = True,
) -> DataLoader[dict[str, Any]]:
    resolved_shuffle = dataset.split_filter == SplitName.TRAIN if shuffle is None else shuffle
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=resolved_shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=pin_memory,
        collate_fn=lambda b: multimodal_collate_fn(b, drop_invalid_in_batch=drop_invalid_in_batch),
    )
