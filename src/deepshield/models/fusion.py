"""Multimodal fusion heads: Late Fusion, Concatenation MLP, and RAGMF."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepshield.config import FusionModelConfig


class LateFusionClassifier(nn.Module):
    """Calibrated late fusion combining independent visual and audio predictions."""

    def __init__(self, config: FusionModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or FusionModelConfig(fusion_type="late")
        self.combiner = nn.Linear(5, self.cfg.num_classes)
        nn.init.zeros_(self.combiner.weight)
        nn.init.zeros_(self.combiner.bias)

    def forward(
        self,
        visual_logits: torch.Tensor,
        audio_logits: torch.Tensor,
        visual_available: torch.Tensor | None = None,
        audio_available: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz = visual_logits.shape[0]
        v_avail = (
            visual_available.to(dtype=visual_logits.dtype).view(bsz, 1)
            if visual_available is not None
            else torch.ones((bsz, 1), dtype=visual_logits.dtype, device=visual_logits.device)
        )
        a_avail = (
            audio_available.to(dtype=audio_logits.dtype).view(bsz, 1)
            if audio_available is not None
            else torch.ones((bsz, 1), dtype=audio_logits.dtype, device=audio_logits.device)
        )

        v_log = visual_logits * v_avail
        a_log = audio_logits * a_avail
        p_v = torch.sigmoid(v_log).clamp(1e-5, 1.0 - 1e-5)
        p_a = torch.sigmoid(a_log).clamp(1e-5, 1.0 - 1e-5)

        # Analytical 4-state log-probability prior projected onto num_classes (default 5 for VCapAV)
        prior_4 = torch.cat(
            [
                torch.log(1.0 - p_v) + torch.log(1.0 - p_a),
                torch.log(p_v) + torch.log(1.0 - p_a),
                torch.log(1.0 - p_v) + torch.log(p_a),
                torch.log(p_v) + torch.log(p_a),
            ],
            dim=-1,
        )
        if self.cfg.num_classes == 5:
            # Map (real, T2A/V2A split prior, T2V, synthetic AV)
            prior_logits = torch.stack(
                [
                    prior_4[:, 0],  # BONAFIDE
                    prior_4[:, 2] - 0.6931,  # SYNTHETIC_AUDIO_T2A
                    prior_4[:, 2] - 0.6931,  # SYNTHETIC_AUDIO_V2A
                    prior_4[:, 1],  # SYNTHETIC_VIDEO_T2V
                    prior_4[:, 3],  # SYNTHETIC_AV
                ],
                dim=-1,
            )
        elif self.cfg.num_classes == 4:
            prior_logits = prior_4
        else:
            prior_logits = torch.zeros(
                (bsz, self.cfg.num_classes), dtype=visual_logits.dtype, device=visual_logits.device
            )
        features = torch.cat([v_log, a_log, p_v, p_a, p_v * p_a], dim=-1)
        logits = prior_logits + self.combiner(features)

        denom = (v_avail + a_avail).clamp(min=1.0)
        weights = torch.cat(
            [v_avail / denom, a_avail / denom, torch.zeros_like(v_avail)], dim=-1
        )
        return {"logits": logits, "modality_weights": weights}


class ConcatenationFusionHead(nn.Module):
    """Concatenation-based MLP fusion over modality embeddings."""

    def __init__(
        self,
        visual_dim: int,
        audio_dim: int,
        sync_dim: int,
        config: FusionModelConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = config or FusionModelConfig(fusion_type="concat")
        d_f = self.cfg.fusion_dim

        self.visual_proj = nn.Sequential(
            nn.Linear(visual_dim, d_f), nn.LayerNorm(d_f), nn.GELU()
        )
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, d_f), nn.LayerNorm(d_f), nn.GELU()
        )
        self.sync_proj = (
            nn.Sequential(nn.Linear(sync_dim, d_f), nn.LayerNorm(d_f), nn.GELU())
            if self.cfg.use_sync_branch
            else None
        )

        in_dim = d_f * (3 if self.cfg.use_sync_branch else 2)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, self.cfg.hidden_dim),
            nn.LayerNorm(self.cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(self.cfg.hidden_dim, self.cfg.hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(self.cfg.hidden_dim // 2, self.cfg.num_classes),
        )

    def forward(
        self,
        visual_emb: torch.Tensor,
        audio_emb: torch.Tensor,
        sync_emb: torch.Tensor | None = None,
        visual_available: torch.Tensor | None = None,
        audio_available: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz = visual_emb.shape[0]
        v_avail = (
            visual_available.to(dtype=visual_emb.dtype).view(bsz, 1)
            if visual_available is not None
            else torch.ones((bsz, 1), dtype=visual_emb.dtype, device=visual_emb.device)
        )
        a_avail = (
            audio_available.to(dtype=audio_emb.dtype).view(bsz, 1)
            if audio_available is not None
            else torch.ones((bsz, 1), dtype=audio_emb.dtype, device=audio_emb.device)
        )

        z_v = self.visual_proj(visual_emb) * v_avail
        z_a = self.audio_proj(audio_emb) * a_avail
        parts = [z_v, z_a]

        if self.sync_proj is not None and sync_emb is not None:
            both_avail = v_avail * a_avail
            z_s = self.sync_proj(sync_emb) * both_avail
            parts.append(z_s)
            active = torch.cat([v_avail, a_avail, both_avail], dim=-1)
        else:
            active = torch.cat([v_avail, a_avail, torch.zeros_like(v_avail)], dim=-1)

        logits = self.mlp(torch.cat(parts, dim=-1))
        weights = active / active.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return {"logits": logits, "modality_weights": weights}


class RAGMFFusionHead(nn.Module):
    """Proposed Reliability-Aware Gated Multimodal Fusion (RAGMF).

    Combines visual, audio, and synchronization embeddings alongside visual-quality
    and audio-quality features to learn per-sample modality reliability gates.
    """

    def __init__(
        self,
        visual_dim: int,
        audio_dim: int,
        sync_dim: int,
        config: FusionModelConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = config or FusionModelConfig(fusion_type="ragmf")
        d_f = self.cfg.fusion_dim

        self.visual_proj = nn.Sequential(
            nn.Linear(visual_dim, d_f), nn.LayerNorm(d_f), nn.GELU()
        )
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, d_f), nn.LayerNorm(d_f), nn.GELU()
        )
        self.sync_proj = nn.Sequential(
            nn.Linear(sync_dim, d_f), nn.LayerNorm(d_f), nn.GELU()
        )

        # Quality features: 8-dim vector + 2 availability flags -> 32-dim quality context
        self.quality_encoder = nn.Sequential(
            nn.Linear(self.cfg.quality_dim + 2, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        gate_in_dim = d_f * 3 + (32 if self.cfg.use_quality_gating else 0)
        self.gate_net = nn.Sequential(
            nn.Linear(gate_in_dim, 64),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout * 0.5),
            nn.Linear(64, 3),  # [visual, audio, sync]
        )

        # Fused representation: [z_weighted, w_v*z_v, w_a*z_a, w_s*z_s, (w_v*z_v)*(w_a*z_a)]
        self.classifier = nn.Sequential(
            nn.Linear(d_f * 5, self.cfg.hidden_dim),
            nn.LayerNorm(self.cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(self.cfg.hidden_dim, self.cfg.hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(self.cfg.hidden_dim // 2, self.cfg.num_classes),
        )

    def forward(
        self,
        visual_emb: torch.Tensor,
        audio_emb: torch.Tensor,
        sync_emb: torch.Tensor,
        quality_vector: torch.Tensor,
        visual_available: torch.Tensor | None = None,
        audio_available: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz = visual_emb.shape[0]
        v_avail = (
            visual_available.to(dtype=visual_emb.dtype).view(bsz, 1)
            if visual_available is not None
            else torch.ones((bsz, 1), dtype=visual_emb.dtype, device=visual_emb.device)
        )
        a_avail = (
            audio_available.to(dtype=audio_emb.dtype).view(bsz, 1)
            if audio_available is not None
            else torch.ones((bsz, 1), dtype=audio_emb.dtype, device=audio_emb.device)
        )

        if not self.cfg.use_visual_branch:
            v_avail = torch.zeros_like(v_avail)
        if not self.cfg.use_audio_branch:
            a_avail = torch.zeros_like(a_avail)
        s_avail = (
            v_avail * a_avail
            if self.cfg.use_sync_branch
            else torch.zeros_like(v_avail)
        )

        z_v = self.visual_proj(visual_emb) * v_avail
        z_a = self.audio_proj(audio_emb) * a_avail
        z_s = self.sync_proj(sync_emb) * s_avail

        gate_inputs = [z_v, z_a, z_s]
        if self.cfg.use_quality_gating:
            q_in = torch.cat([quality_vector.to(dtype=z_v.dtype), v_avail, a_avail], dim=-1)
            gate_inputs.append(self.quality_encoder(q_in))

        raw_gate_logits = self.gate_net(torch.cat(gate_inputs, dim=-1))
        avail_mask = torch.cat([v_avail, a_avail, s_avail], dim=-1) > 0.5

        any_avail = avail_mask.any(dim=-1, keepdim=True)
        safe_mask = torch.where(any_avail, avail_mask, torch.ones_like(avail_mask))
        masked_logits = raw_gate_logits.masked_fill(~safe_mask, -1e9)
        weights = F.softmax(masked_logits, dim=-1) * avail_mask.to(dtype=raw_gate_logits.dtype)

        w_v = weights[:, 0:1]
        w_a = weights[:, 1:2]
        w_s = weights[:, 2:3]

        wv_zv = w_v * z_v
        wa_za = w_a * z_a
        ws_zs = w_s * z_s
        z_weighted = wv_zv + wa_za + ws_zs
        z_interact = wv_zv * wa_za

        fused = torch.cat([z_weighted, wv_zv, wa_za, ws_zs, z_interact], dim=-1)
        logits = self.classifier(fused)
        return {
            "logits": logits,
            "modality_weights": weights,
            "gate_logits": raw_gate_logits,
        }
