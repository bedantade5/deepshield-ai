"""GRU-based temporal modeling over visual frame embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from deepshield.config import VisualModelConfig
from deepshield.models.visual_encoder import VisualFrameEncoder


class TemporalAttentionPooling(nn.Module):
    """Masked additive attention pooling over sequence embeddings `[B, T, D]`."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, max(32, hidden_dim // 2)),
            nn.Tanh(),
            nn.Linear(max(32, hidden_dim // 2), 1),
        )

    def forward(
        self,
        seq_features: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw_scores = self.score(seq_features).squeeze(-1)  # [B, T]
        mask_bool = mask.bool()

        # Guard against all-False rows so softmax never yields NaN.
        any_valid = mask_bool.any(dim=1, keepdim=True)
        safe_mask = torch.where(any_valid, mask_bool, torch.ones_like(mask_bool))
        masked_scores = raw_scores.masked_fill(~safe_mask, -1e9)
        attn_weights = torch.softmax(masked_scores, dim=1)
        attn_weights = attn_weights * any_valid.to(dtype=attn_weights.dtype)
        pooled = torch.bmm(attn_weights.unsqueeze(1), seq_features).squeeze(1)
        return pooled, attn_weights


class TemporalGRUClassifier(nn.Module):
    """Processes frame embeddings `[B, T, D]` with a GRU and classifies genuineness."""

    def __init__(self, config: VisualModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or VisualModelConfig()
        gru_out_dim = self.cfg.gru_hidden_size * (2 if self.cfg.gru_bidirectional else 1)

        self.gru = nn.GRU(
            input_size=self.cfg.embedding_dim,
            hidden_size=self.cfg.gru_hidden_size,
            num_layers=self.cfg.gru_num_layers,
            batch_first=True,
            dropout=self.cfg.dropout if self.cfg.gru_num_layers > 1 else 0.0,
            bidirectional=self.cfg.gru_bidirectional,
        )
        self.norm = nn.LayerNorm(gru_out_dim)
        self.attn_pool = TemporalAttentionPooling(gru_out_dim)
        self.head = nn.Sequential(
            nn.Dropout(self.cfg.dropout),
            nn.Linear(gru_out_dim, 1),
        )
        self.output_dim = gru_out_dim

    def forward(
        self,
        frame_embeddings: torch.Tensor,
        visual_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, n_frames, _ = frame_embeddings.shape
        if visual_mask is None:
            visual_mask = torch.ones((bsz, n_frames), dtype=torch.bool, device=frame_embeddings.device)

        lengths = visual_mask.long().sum(dim=1).clamp(min=1).cpu()
        packed = pack_padded_sequence(
            frame_embeddings,
            lengths=lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.gru(packed)
        seq_out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=n_frames,
        )
        seq_out = self.norm(seq_out)

        pooling = self.cfg.temporal_pooling.strip().lower()
        if pooling == "attention":
            seq_emb, attn_weights = self.attn_pool(seq_out, visual_mask)
        elif pooling == "mean":
            mask_f = visual_mask.to(dtype=seq_out.dtype).unsqueeze(-1)
            denom = mask_f.sum(dim=1).clamp(min=1.0)
            seq_emb = (seq_out * mask_f).sum(dim=1) / denom
            attn_weights = (mask_f.squeeze(-1) / denom)
        elif pooling == "last":
            last_idx = (visual_mask.long().sum(dim=1).clamp(min=1) - 1).to(seq_out.device)
            seq_emb = seq_out[torch.arange(bsz, device=seq_out.device), last_idx]
            attn_weights = torch.zeros((bsz, n_frames), dtype=seq_out.dtype, device=seq_out.device)
            attn_weights[torch.arange(bsz, device=seq_out.device), last_idx] = 1.0
        else:
            raise ValueError(f"Unsupported temporal_pooling mode: {self.cfg.temporal_pooling!r}")

        logits = self.head(seq_emb)
        return {
            "logits": logits,
            "probs": torch.sigmoid(logits),
            "embeddings": seq_emb,
            "attention_weights": attn_weights,
        }


class VisualTemporalModel(nn.Module):
    """End-to-end CNN + GRU visual scene synthesis detector."""

    def __init__(self, config: VisualModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or VisualModelConfig()
        self.encoder = VisualFrameEncoder(self.cfg)
        self.temporal = TemporalGRUClassifier(self.cfg)

    def forward(
        self,
        scene_frames: torch.Tensor,
        visual_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if scene_frames.ndim == 4:
            scene_frames = scene_frames.unsqueeze(1)
        frame_embeddings = self.encoder(scene_frames, visual_mask=visual_mask)
        temporal_out = self.temporal(frame_embeddings, visual_mask=visual_mask)
        temporal_out["frame_embeddings"] = frame_embeddings
        return temporal_out


def build_visual_model(config: VisualModelConfig | None = None) -> nn.Module:
    """Instantiate either `frame_cnn` or `cnn_gru` visual detection model."""
    from deepshield.models.visual_encoder import FrameVisualClassifier

    cfg = config or VisualModelConfig()
    variant = cfg.variant.strip().lower()
    if variant == "frame_cnn":
        return FrameVisualClassifier(cfg)
    if variant == "cnn_gru":
        return VisualTemporalModel(cfg)
    raise ValueError(f"Unsupported visual model variant: {cfg.variant!r}")
