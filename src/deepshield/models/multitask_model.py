"""End-to-end multitask multimodal model combining scene, audio, sync, and fusion."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from deepshield.config import (
    AudioModelConfig,
    FusionModelConfig,
    SyncModelConfig,
    VisualModelConfig,
)
from deepshield.models.audio_encoder import build_audio_model
from deepshield.models.fusion import (
    ConcatenationFusionHead,
    LateFusionClassifier,
    RAGMFFusionHead,
)
from deepshield.models.sync_encoder import AudioVisualSyncModel
from deepshield.models.visual_temporal import build_visual_model


def _infer_backbone_embedding_dim(model: nn.Module, fallback: int) -> int:
    if hasattr(model, "temporal") and hasattr(model.temporal, "output_dim"):
        return int(model.temporal.output_dim)
    if hasattr(model, "cfg") and hasattr(model.cfg, "embedding_dim"):
        return int(model.cfg.embedding_dim)
    return fallback


class MultitaskMultimodalModel(nn.Module):
    """Joint VCapAV category detector with auxiliary visual, audio, and sync outputs."""

    def __init__(
        self,
        visual_config: VisualModelConfig | None = None,
        audio_config: AudioModelConfig | None = None,
        sync_config: SyncModelConfig | None = None,
        fusion_config: FusionModelConfig | None = None,
    ) -> None:
        super().__init__()
        self.v_cfg = visual_config or VisualModelConfig()
        self.a_cfg = audio_config or AudioModelConfig()
        self.s_cfg = sync_config or SyncModelConfig()
        self.f_cfg = fusion_config or FusionModelConfig()

        self.visual_branch = build_visual_model(self.v_cfg)
        self.audio_branch = build_audio_model(self.a_cfg)
        self.sync_branch = AudioVisualSyncModel(self.s_cfg)

        visual_dim = _infer_backbone_embedding_dim(
            self.visual_branch, self.v_cfg.embedding_dim
        )
        audio_dim = int(self.a_cfg.embedding_dim)
        sync_dim = int(self.s_cfg.embedding_dim)

        if self.f_cfg.freeze_unimodal_encoders:
            for p in self.visual_branch.parameters():
                p.requires_grad = False
            for p in self.audio_branch.parameters():
                p.requires_grad = False
        if self.f_cfg.freeze_sync_encoder:
            for p in self.sync_branch.parameters():
                p.requires_grad = False

        fusion_type = self.f_cfg.fusion_type.strip().lower()
        if fusion_type == "late":
            self.fusion_head: nn.Module = LateFusionClassifier(self.f_cfg)
        elif fusion_type == "concat":
            self.fusion_head = ConcatenationFusionHead(
                visual_dim=visual_dim,
                audio_dim=audio_dim,
                sync_dim=sync_dim,
                config=self.f_cfg,
            )
        elif fusion_type == "ragmf":
            self.fusion_head = RAGMFFusionHead(
                visual_dim=visual_dim,
                audio_dim=audio_dim,
                sync_dim=sync_dim,
                config=self.f_cfg,
            )
        else:
            raise ValueError(f"Unsupported fusion_type: {self.f_cfg.fusion_type!r}")

        self.fusion_type = fusion_type
        self.visual_dim = visual_dim
        self.audio_dim = audio_dim
        self.sync_dim = sync_dim

    def train(self, mode: bool = True) -> MultitaskMultimodalModel:
        super().train(mode)
        if self.f_cfg.freeze_unimodal_encoders:
            self.visual_branch.eval()
            self.audio_branch.eval()
        if self.f_cfg.freeze_sync_encoder:
            self.sync_branch.eval()
        return self

    def load_pretrained_branches(
        self,
        visual_checkpoint: Path | str | None = None,
        audio_checkpoint: Path | str | None = None,
        sync_checkpoint: Path | str | None = None,
        map_location: str | torch.device = "cpu",
    ) -> None:
        from deepshield.training.checkpoint import load_checkpoint

        if visual_checkpoint is not None:
            load_checkpoint(visual_checkpoint, model=self.visual_branch, map_location=map_location)
        if audio_checkpoint is not None:
            load_checkpoint(audio_checkpoint, model=self.audio_branch, map_location=map_location)
        if sync_checkpoint is not None:
            load_checkpoint(sync_checkpoint, model=self.sync_branch, map_location=map_location)

    def forward(
        self,
        scene_frames: torch.Tensor,
        log_mel: torch.Tensor,
        visual_mask: torch.Tensor | None = None,
        audio_mask: torch.Tensor | None = None,
        quality_vector: torch.Tensor | None = None,
        visual_available: torch.Tensor | None = None,
        audio_available: torch.Tensor | None = None,
        window_frame_indices: torch.Tensor | None = None,
        window_mel_bounds: torch.Tensor | None = None,
        window_valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz = scene_frames.shape[0]
        device = scene_frames.device
        dtype = scene_frames.dtype

        if self.f_cfg.use_visual_branch:
            if self.f_cfg.freeze_unimodal_encoders:
                with torch.no_grad():
                    vis_out = self.visual_branch(scene_frames, visual_mask=visual_mask)
            else:
                vis_out = self.visual_branch(scene_frames, visual_mask=visual_mask)
            vis_logits = vis_out["logits"]
            vis_emb = vis_out["embeddings"]
        else:
            vis_logits = torch.zeros((bsz, 1), dtype=dtype, device=device)
            vis_emb = torch.zeros((bsz, self.visual_dim), dtype=dtype, device=device)

        if self.f_cfg.use_audio_branch:
            if self.f_cfg.freeze_unimodal_encoders:
                with torch.no_grad():
                    aud_out = self.audio_branch(log_mel, audio_mask=audio_mask)
            else:
                aud_out = self.audio_branch(log_mel, audio_mask=audio_mask)
            aud_logits = aud_out["logits"]
            aud_emb = aud_out["embeddings"]
        else:
            aud_logits = torch.zeros((bsz, 1), dtype=dtype, device=device)
            aud_emb = torch.zeros((bsz, self.audio_dim), dtype=dtype, device=device)

        if self.f_cfg.use_sync_branch and self.fusion_type != "late":
            if self.f_cfg.freeze_sync_encoder:
                with torch.no_grad():
                    sync_out = self.sync_branch(
                        scene_frames=scene_frames,
                        log_mel=log_mel,
                        visual_mask=visual_mask,
                        audio_mask=audio_mask,
                        window_frame_indices=window_frame_indices,
                        window_mel_bounds=window_mel_bounds,
                        window_valid_mask=window_valid_mask,
                    )
            else:
                sync_out = self.sync_branch(
                    scene_frames=scene_frames,
                    log_mel=log_mel,
                    visual_mask=visual_mask,
                    audio_mask=audio_mask,
                    window_frame_indices=window_frame_indices,
                    window_mel_bounds=window_mel_bounds,
                    window_valid_mask=window_valid_mask,
                )
            sync_logits = sync_out["logits"]
            sync_emb = sync_out["embeddings"]
        else:
            sync_logits = torch.zeros((bsz, 1), dtype=dtype, device=device)
            sync_emb = torch.zeros((bsz, self.sync_dim), dtype=dtype, device=device)

        if quality_vector is None:
            quality_vector = torch.zeros((bsz, self.f_cfg.quality_dim), dtype=dtype, device=device)

        if self.fusion_type == "late":
            fused = self.fusion_head(
                visual_logits=vis_logits,
                audio_logits=aud_logits,
                visual_available=visual_available,
                audio_available=audio_available,
            )
        elif self.fusion_type == "concat":
            fused = self.fusion_head(
                visual_emb=vis_emb,
                audio_emb=aud_emb,
                sync_emb=sync_emb,
                visual_available=visual_available,
                audio_available=audio_available,
            )
        else:
            fused = self.fusion_head(
                visual_emb=vis_emb,
                audio_emb=aud_emb,
                sync_emb=sync_emb,
                quality_vector=quality_vector,
                visual_available=visual_available,
                audio_available=audio_available,
            )

        logits = fused["logits"]
        return {
            "logits": logits,
            "probs": torch.softmax(logits, dim=-1),
            "visual_logits": vis_logits,
            "visual_probs": torch.sigmoid(vis_logits),
            "audio_logits": aud_logits,
            "audio_probs": torch.sigmoid(aud_logits),
            "sync_logits": sync_logits,
            "sync_probs": torch.sigmoid(sync_logits),
            "modality_weights": fused["modality_weights"],
            "visual_embeddings": vis_emb,
            "audio_embeddings": aud_emb,
            "sync_embeddings": sync_emb,
        }
