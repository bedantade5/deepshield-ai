"""Training engine, trainer, checkpoints, and modality training pipelines."""

from deepshield.training.checkpoint import load_checkpoint, save_checkpoint
from deepshield.training.engine import EpochResult, run_binary_epoch
from deepshield.training.train_audio import (
    predict_audio_from_checkpoint,
    train_audio_model,
)
from deepshield.training.train_fusion import run_multitask_epoch, train_fusion_model
from deepshield.training.train_sync import train_sync_model
from deepshield.training.train_visual import (
    compare_visual_frame_vs_temporal,
    predict_visual_from_checkpoint,
    train_visual_model,
)
from deepshield.training.trainer import Trainer, TrainingSummary

__all__ = [
    "EpochResult",
    "Trainer",
    "TrainingSummary",
    "compare_visual_frame_vs_temporal",
    "load_checkpoint",
    "predict_audio_from_checkpoint",
    "predict_visual_from_checkpoint",
    "run_binary_epoch",
    "run_multitask_epoch",
    "save_checkpoint",
    "train_audio_model",
    "train_fusion_model",
    "train_sync_model",
    "train_visual_model",
]
