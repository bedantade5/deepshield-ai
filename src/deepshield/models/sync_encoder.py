"""Audio-visual environmental scene-correspondence synchronization encoder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepshield.config import SyncModelConfig


class SceneSyncEncoder(nn.Module):
    """Encodes a sequence of visual scene frames `[B, T, 3, H, W]` into `[B, D]`."""

    def __init__(self, config: SyncModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or SyncModelConfig()
        h = self.cfg.hidden_dim

        self.spatial = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, h, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(h),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.temporal = nn.GRU(
            input_size=h,
            hidden_size=h // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.projector = nn.Sequential(
            nn.Linear(h, self.cfg.embedding_dim),
            nn.LayerNorm(self.cfg.embedding_dim),
            nn.GELU(),
        )

    def forward(
        self,
        scene_frames: torch.Tensor,
        visual_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, n_frames, c, h_img, w_img = scene_frames.shape
        flat = scene_frames.reshape(bsz * n_frames, c, h_img, w_img)
        spatial_feats = self.spatial(flat).flatten(1).reshape(bsz, n_frames, -1)

        if visual_mask is not None:
            mask_f = visual_mask.to(dtype=spatial_feats.dtype).unsqueeze(-1)
            spatial_feats = spatial_feats * mask_f

        seq_out, _ = self.temporal(spatial_feats)
        if visual_mask is not None:
            mask_f = visual_mask.to(dtype=seq_out.dtype).unsqueeze(-1)
            denom = mask_f.sum(dim=1).clamp(min=1.0)
            pooled = (seq_out * mask_f).sum(dim=1) / denom
        else:
            pooled = seq_out.mean(dim=1)
        return self.projector(pooled)


class AudioSyncEncoder(nn.Module):
    """Encodes an environmental Log-Mel spectrogram `[B, 1, n_mels, T_a]` into `[B, D]`."""

    def __init__(self, config: SyncModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or SyncModelConfig()
        h = self.cfg.hidden_dim

        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=(2, 2), padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, h, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(h),
            nn.GELU(),
        )
        self.projector = nn.Sequential(
            nn.Linear(h, self.cfg.embedding_dim),
            nn.LayerNorm(self.cfg.embedding_dim),
            nn.GELU(),
        )

    def forward(
        self,
        log_mel: torch.Tensor,
        audio_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if log_mel.ndim == 3:
            log_mel = log_mel.unsqueeze(1)
        mean = log_mel.mean(dim=(2, 3), keepdim=True)
        std = log_mel.std(dim=(2, 3), keepdim=True).clamp(min=1e-5)
        normed = (log_mel - mean) / std

        feats = self.conv(normed).mean(dim=2)
        if audio_mask is not None and feats.shape[2] > 0:
            down_mask = F.adaptive_max_pool1d(
                audio_mask.to(dtype=feats.dtype).unsqueeze(1), output_size=feats.shape[2]
            )
            denom = down_mask.sum(dim=2).clamp(min=1.0)
            pooled = (feats * down_mask).sum(dim=2) / denom
        else:
            pooled = feats.mean(dim=2)
        return self.projector(pooled)


def shift_audio_temporally(
    log_mel: torch.Tensor,
    audio_mask: torch.Tensor | None,
    shift_frames: torch.Tensor | int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Create controlled non-matching audio pairs via per-sample temporal Mel shifts."""
    bsz, _, _, t_frames = log_mel.shape
    shifts = (
        torch.full((bsz,), shift_frames, dtype=torch.int64, device=log_mel.device)
        if isinstance(shift_frames, int)
        else shift_frames.to(device=log_mel.device, dtype=torch.int64)
    )

    shifted_mel = torch.empty_like(log_mel)
    shifted_mask = torch.empty_like(audio_mask) if audio_mask is not None else None

    for i in range(bsz):
        s = int(shifts[i].item())
        valid_len = int(audio_mask[i].sum().item()) if audio_mask is not None else t_frames
        if valid_len > 1:
            eff_shift = s % valid_len
            if eff_shift == 0:
                eff_shift = max(1, valid_len // 3)
            shifted_mel[i, :, :, :valid_len] = torch.roll(
                log_mel[i, :, :, :valid_len], shifts=eff_shift, dims=-1
            )
            if valid_len < t_frames:
                shifted_mel[i, :, :, valid_len:] = log_mel[i, :, :, valid_len:]
        else:
            shifted_mel[i] = log_mel[i]
        if shifted_mask is not None and audio_mask is not None:
            shifted_mask[i] = audio_mask[i]

    return shifted_mel, shifted_mask


class AudioVisualSyncModel(nn.Module):
    """Learns whether environmental audio corresponds to the visual scene."""

    def __init__(self, config: SyncModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or SyncModelConfig()
        d = self.cfg.embedding_dim

        self.scene_encoder = SceneSyncEncoder(self.cfg)
        self.audio_encoder = AudioSyncEncoder(self.cfg)
        self.pair_head = nn.Sequential(
            nn.Linear(d * 4, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, 1),
        )
        self.sync_embed_proj = nn.Sequential(
            nn.Linear(d * 4, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )

    def forward_pair(
        self,
        scene_frames: torch.Tensor,
        log_mel: torch.Tensor,
        visual_mask: torch.Tensor | None = None,
        audio_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        scene_emb = F.normalize(self.scene_encoder(scene_frames, visual_mask), p=2, dim=-1)
        audio_emb = F.normalize(self.audio_encoder(log_mel, audio_mask), p=2, dim=-1)

        cosine_sim = (scene_emb * audio_emb).sum(dim=-1, keepdim=True)
        pair_vec = torch.cat(
            [scene_emb, audio_emb, torch.abs(scene_emb - audio_emb), scene_emb * audio_emb],
            dim=-1,
        )
        logits = self.pair_head(pair_vec)
        sync_embedding = self.sync_embed_proj(pair_vec)
        return {
            "logits": logits,
            "probs": torch.sigmoid(logits),
            "cosine_sim": cosine_sim,
            "scene_emb": scene_emb,
            "audio_emb": audio_emb,
            "embeddings": sync_embedding,
        }

    def forward(
        self,
        scene_frames: torch.Tensor,
        log_mel: torch.Tensor,
        visual_mask: torch.Tensor | None = None,
        audio_mask: torch.Tensor | None = None,
        window_frame_indices: torch.Tensor | None = None,
        window_mel_bounds: torch.Tensor | None = None,
        window_valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if (
            window_frame_indices is None
            or window_mel_bounds is None
            or window_valid_mask is None
            or window_frame_indices.shape[1] == 0
            or not bool(window_valid_mask.any())
        ):
            out = self.forward_pair(
                scene_frames=scene_frames,
                log_mel=log_mel,
                visual_mask=visual_mask,
                audio_mask=audio_mask,
            )
            out["window_sync_scores"] = out["probs"]
            return out

        bsz = scene_frames.shape[0]
        t_v = scene_frames.shape[1]
        t_mel = log_mel.shape[-1]

        win_embeddings: list[torch.Tensor] = []
        win_logits: list[torch.Tensor] = []
        win_cosines: list[torch.Tensor] = []

        for b in range(bsz):
            b_embs: list[torch.Tensor] = []
            b_logits: list[torch.Tensor] = []
            b_cos: list[torch.Tensor] = []
            valid_indices = torch.nonzero(window_valid_mask[b], as_tuple=False).flatten()

            for w_idx_t in valid_indices:
                w_idx = int(w_idx_t.item())
                f_idx = window_frame_indices[b, w_idx]
                valid_f = f_idx[f_idx >= 0].clamp(max=max(0, t_v - 1))
                m_start = int(window_mel_bounds[b, w_idx, 0].item())
                m_end = int(window_mel_bounds[b, w_idx, 1].item())
                m_start = max(0, min(m_start, max(0, t_mel - 1)))
                m_end = max(m_start + 1, min(m_end, t_mel))

                if valid_f.numel() == 0 or t_mel == 0:
                    continue

                w_scene = scene_frames[b, valid_f].unsqueeze(0)
                w_vmask = visual_mask[b, valid_f].unsqueeze(0) if visual_mask is not None else None
                w_mel = log_mel[b : b + 1, :, :, m_start:m_end]
                w_amask = audio_mask[b : b + 1, m_start:m_end] if audio_mask is not None else None
                pair_out = self.forward_pair(w_scene, w_mel, w_vmask, w_amask)
                b_embs.append(pair_out["embeddings"].squeeze(0))
                b_logits.append(pair_out["logits"].squeeze(0))
                b_cos.append(pair_out["cosine_sim"].squeeze(0))

            if not b_embs:
                pair_out = self.forward_pair(
                    scene_frames[b : b + 1],
                    log_mel[b : b + 1],
                    visual_mask[b : b + 1] if visual_mask is not None else None,
                    audio_mask[b : b + 1] if audio_mask is not None else None,
                )
                win_embeddings.append(pair_out["embeddings"].squeeze(0))
                win_logits.append(pair_out["logits"].squeeze(0))
                win_cosines.append(pair_out["cosine_sim"].squeeze(0))
            else:
                win_embeddings.append(torch.stack(b_embs, dim=0).mean(dim=0))
                win_logits.append(torch.stack(b_logits, dim=0).mean(dim=0))
                win_cosines.append(torch.stack(b_cos, dim=0).mean(dim=0))

        emb_batch = torch.stack(win_embeddings, dim=0)
        logits_batch = torch.stack(win_logits, dim=0)
        cos_batch = torch.stack(win_cosines, dim=0)
        return {
            "logits": logits_batch,
            "probs": torch.sigmoid(logits_batch),
            "cosine_sim": cos_batch,
            "embeddings": emb_batch,
            "window_sync_scores": torch.sigmoid(logits_batch),
        }
