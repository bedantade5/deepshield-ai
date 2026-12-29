"""Audio deepfake detection encoders (Log-Mel CNN and optional Wav2Vec2)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepshield.config import AudioModelConfig
from deepshield.utils.logger import get_logger

logger = get_logger(__name__)


class _ConvBlock2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, pool_freq: int = 2, pool_time: int = 2) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.GELU()
        self.pool = nn.MaxPool2d(kernel_size=(pool_freq, pool_time)) if (pool_freq > 1 or pool_time > 1) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.conv(x) + self.skip(x))
        return self.pool(out)


class AudioLogMelCNN(nn.Module):
    """2D Residual CNN classifier operating on `[B, 1, n_mels, T_a]` Log-Mel spectrograms."""

    def __init__(self, config: AudioModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or AudioModelConfig()
        c = self.cfg.base_channels

        self.features = nn.Sequential(
            _ConvBlock2d(1, c, pool_freq=2, pool_time=2),
            _ConvBlock2d(c, c * 2, pool_freq=2, pool_time=2),
            _ConvBlock2d(c * 2, c * 4, pool_freq=2, pool_time=2),
            _ConvBlock2d(c * 4, c * 8, pool_freq=2, pool_time=1),
        )
        feat_channels = c * 8
        self.temporal_attn = nn.Sequential(
            nn.Linear(feat_channels, max(32, feat_channels // 2)),
            nn.Tanh(),
            nn.Linear(max(32, feat_channels // 2), 1),
        )
        self.projector = nn.Sequential(
            nn.Linear(feat_channels * 2, self.cfg.embedding_dim),
            nn.LayerNorm(self.cfg.embedding_dim),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
        )
        self.classifier = nn.Linear(self.cfg.embedding_dim, 1)

    @staticmethod
    def _normalize_spectrogram(log_mel: torch.Tensor, audio_mask: torch.Tensor | None) -> torch.Tensor:
        if audio_mask is None:
            mean = log_mel.mean(dim=(2, 3), keepdim=True)
            std = log_mel.std(dim=(2, 3), keepdim=True).clamp(min=1e-5)
            return (log_mel - mean) / std

        mask_4d = audio_mask.to(dtype=log_mel.dtype).view(log_mel.shape[0], 1, 1, -1)
        count = (mask_4d.sum(dim=3, keepdim=True) * log_mel.shape[2]).clamp(min=1.0)
        mean = (log_mel * mask_4d).sum(dim=(2, 3), keepdim=True) / count
        var = (((log_mel - mean) ** 2) * mask_4d).sum(dim=(2, 3), keepdim=True) / count
        std = torch.sqrt(var.clamp(min=1e-6))
        return ((log_mel - mean) / std) * mask_4d

    def forward(
        self,
        log_mel: torch.Tensor,
        audio_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if log_mel.ndim == 3:
            log_mel = log_mel.unsqueeze(1)

        normed = self._normalize_spectrogram(log_mel, audio_mask)
        feat_map = self.features(normed)  # [B, C, F', T']
        seq = feat_map.mean(dim=2).transpose(1, 2)  # [B, T', C]
        t_out = seq.shape[1]

        if audio_mask is not None:
            down_mask = F.adaptive_max_pool1d(
                audio_mask.to(dtype=seq.dtype).unsqueeze(1), output_size=t_out
            ).squeeze(1) > 0.5
        else:
            down_mask = torch.ones((seq.shape[0], t_out), dtype=torch.bool, device=seq.device)

        any_valid = down_mask.any(dim=1, keepdim=True)
        safe_mask = torch.where(any_valid, down_mask, torch.ones_like(down_mask))
        scores = self.temporal_attn(seq).squeeze(-1).masked_fill(~safe_mask, -1e9)
        attn_weights = torch.softmax(scores, dim=1) * any_valid.to(dtype=seq.dtype)

        attn_pool = torch.bmm(attn_weights.unsqueeze(1), seq).squeeze(1)
        mask_f = down_mask.to(dtype=seq.dtype).unsqueeze(-1)
        mean_pool = (seq * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        embeddings = self.projector(torch.cat([mean_pool, attn_pool], dim=-1))
        logits = self.classifier(embeddings)
        return {
            "logits": logits,
            "probs": torch.sigmoid(logits),
            "embeddings": embeddings,
            "attention_weights": attn_weights,
        }


class Wav2Vec2AudioClassifier(nn.Module):
    """Optional Wav2Vec2-based binary audio deepfake classifier."""

    def __init__(self, config: AudioModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or AudioModelConfig()
        import os

        # DeepShield uses PyTorch exclusively; prevent `transformers` from importing TensorFlow.
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
        from transformers import Wav2Vec2Config, Wav2Vec2Model  # type: ignore

        if self.cfg.wav2vec2_pretrained:
            self.backbone = Wav2Vec2Model.from_pretrained(self.cfg.wav2vec2_model_name)
        else:
            w2v_cfg = Wav2Vec2Config(
                hidden_size=256,
                num_hidden_layers=2,
                num_attention_heads=4,
                intermediate_size=512,
                conv_dim=(64, 64, 64, 64, 64, 64, 64),
            )
            self.backbone = Wav2Vec2Model(w2v_cfg)

        if self.cfg.freeze_feature_extractor and hasattr(self.backbone, "freeze_feature_encoder"):
            self.backbone.freeze_feature_encoder()

        hidden_size = int(self.backbone.config.hidden_size)
        self.projector = nn.Sequential(
            nn.Linear(hidden_size, self.cfg.embedding_dim),
            nn.LayerNorm(self.cfg.embedding_dim),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
        )
        self.classifier = nn.Linear(self.cfg.embedding_dim, 1)

    def forward(
        self,
        waveform: torch.Tensor,
        waveform_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        min_samples = 4000  # Ensures >= 12 CNN frames (> default Wav2Vec2 mask_time_length=10).
        if waveform.shape[1] < min_samples:
            pad_len = min_samples - waveform.shape[1]
            waveform = F.pad(waveform, (0, pad_len))
            if waveform_mask is not None:
                waveform_mask = F.pad(waveform_mask, (0, pad_len), value=False)

        attention_mask = waveform_mask.long() if waveform_mask is not None else None
        outputs = self.backbone(input_values=waveform, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # [B, T', H]

        if waveform_mask is not None:
            feat_mask = self.backbone._get_feature_vector_attention_mask(
                hidden.shape[1], attention_mask
            ).to(dtype=hidden.dtype).unsqueeze(-1)
            pooled = (hidden * feat_mask).sum(dim=1) / feat_mask.sum(dim=1).clamp(min=1.0)
        else:
            pooled = hidden.mean(dim=1)

        embeddings = self.projector(pooled)
        logits = self.classifier(embeddings)
        return {
            "logits": logits,
            "probs": torch.sigmoid(logits),
            "embeddings": embeddings,
        }


def build_audio_model(config: AudioModelConfig | None = None) -> nn.Module:
    """Instantiate either `audio_cnn` or optional `wav2vec2` audio detector."""
    cfg = config or AudioModelConfig()
    variant = cfg.variant.strip().lower()
    if variant == "audio_cnn":
        return AudioLogMelCNN(cfg)
    if variant == "wav2vec2":
        return Wav2Vec2AudioClassifier(cfg)
    raise ValueError(f"Unsupported audio model variant: {cfg.variant!r}")
