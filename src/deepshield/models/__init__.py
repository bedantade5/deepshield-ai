"""Visual and audio deepfake detection architectures."""

from deepshield.models.audio_encoder import (
    AudioLogMelCNN,
    Wav2Vec2AudioClassifier,
    build_audio_model,
)
from deepshield.models.fusion import (
    ConcatenationFusionHead,
    LateFusionClassifier,
    RAGMFFusionHead,
)
from deepshield.models.multitask_model import MultitaskMultimodalModel
from deepshield.models.sync_encoder import (
    AudioSyncEncoder,
    AudioVisualSyncModel,
    SceneSyncEncoder,
    shift_audio_temporally,
)
from deepshield.models.visual_encoder import (
    BuiltinEfficientNet,
    BuiltinXceptionNet,
    FrameVisualClassifier,
    VisualFrameEncoder,
    build_visual_backbone,
)
from deepshield.models.visual_temporal import (
    TemporalAttentionPooling,
    TemporalGRUClassifier,
    VisualTemporalModel,
    build_visual_model,
)

__all__ = [
    "AudioLogMelCNN",
    "AudioSyncEncoder",
    "AudioVisualSyncModel",
    "BuiltinEfficientNet",
    "BuiltinXceptionNet",
    "ConcatenationFusionHead",
    "FrameVisualClassifier",
    "LateFusionClassifier",
    "MultitaskMultimodalModel",
    "RAGMFFusionHead",
    "SceneSyncEncoder",
    "TemporalAttentionPooling",
    "TemporalGRUClassifier",
    "VisualFrameEncoder",
    "VisualTemporalModel",
    "Wav2Vec2AudioClassifier",
    "build_audio_model",
    "build_visual_backbone",
    "build_visual_model",
    "shift_audio_temporally",
]
