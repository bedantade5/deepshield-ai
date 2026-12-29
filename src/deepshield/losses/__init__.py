"""Loss functions for classification, synchronization, and multitask training."""

from deepshield.losses.classification import (
    BinaryClassificationLoss,
    MulticlassClassificationLoss,
    compute_class_weights_from_labels,
    compute_pos_weight_from_labels,
)
from deepshield.losses.multitask import MultitaskFusionLoss
from deepshield.losses.synchronization import SynchronizationLoss

__all__ = [
    "BinaryClassificationLoss",
    "MulticlassClassificationLoss",
    "MultitaskFusionLoss",
    "SynchronizationLoss",
    "compute_class_weights_from_labels",
    "compute_pos_weight_from_labels",
]
