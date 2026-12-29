"""Unified DeepShield AI inference analyzer loading trained checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from deepshield.config import (
    AudioModelConfig,
    FusionModelConfig,
    ProjectConfig,
    SyncModelConfig,
    VisualModelConfig,
    load_config,
)
from deepshield.explainability.audio_explanation import compute_audio_explanation
from deepshield.explainability.fusion_analysis import explain_fusion_decision
from deepshield.explainability.gradcam import compute_visual_gradcam
from deepshield.inference.aggregation import (
    VideoAnalysisResult,
    VideoMetadataSummary,
    VisualArtifactBundle,
    aggregate_prediction_probabilities,
)
from deepshield.inference.audio_pipeline import prepare_audio_for_inference
from deepshield.inference.video_pipeline import (
    prepare_video_for_inference,
    validate_video_file,
)
from deepshield.inference.windowing import compute_exploratory_window_scores
from deepshield.models.multitask_model import MultitaskMultimodalModel
from deepshield.preprocessing.quality import assess_modality_quality
from deepshield.training.checkpoint import load_checkpoint
from deepshield.utils.device import resolve_device


def discover_checkpoints(checkpoints_dir: Path | str) -> dict[str, list[Path]]:
    """Scan `checkpoints_dir` for trained fusion, visual, audio, and sync `.pt` files."""
    root = Path(checkpoints_dir).expanduser().resolve()
    found: dict[str, list[Path]] = {
        "fusion": [],
        "visual": [],
        "audio": [],
        "sync": [],
    }
    if not root.is_dir():
        return found

    for ckpt in sorted(root.glob("*.pt")):
        name = ckpt.name.lower()
        if "fusion" in name or "ragmf" in name or "concat" in name or "late" in name:
            found["fusion"].append(ckpt)
        elif "visual" in name:
            found["visual"].append(ckpt)
        elif "audio" in name:
            found["audio"].append(ckpt)
        elif "sync" in name:
            found["sync"].append(ckpt)
    return found


class DeepShieldAnalyzer:
    """Unified inference orchestrator powered strictly by trained checkpoints."""

    def __init__(
        self,
        project_config: ProjectConfig | None = None,
        fusion_checkpoint: Path | str | None = None,
        visual_checkpoint: Path | str | None = None,
        audio_checkpoint: Path | str | None = None,
        sync_checkpoint: Path | str | None = None,
        device: str = "auto",
    ) -> None:
        self.cfg = project_config or load_config()
        self.device = resolve_device(device)
        self.checkpoint_info: dict[str, Any] = {}

        if fusion_checkpoint is not None:
            ckpt_path = Path(fusion_checkpoint).expanduser().resolve()
            payload = load_checkpoint(ckpt_path, map_location=self.device)
            mc = payload.get("model_config", {})
            v_cfg = VisualModelConfig(**mc.get("visual", {})).model_copy(update={"pretrained": False})
            a_cfg = AudioModelConfig(**mc.get("audio", {})).model_copy(update={"wav2vec2_pretrained": False})
            s_cfg = SyncModelConfig(**mc.get("sync", {}))
            f_cfg = FusionModelConfig(**mc.get("fusion", {}))

            self.model = MultitaskMultimodalModel(v_cfg, a_cfg, s_cfg, f_cfg).to(self.device)
            self.model.load_state_dict(payload["model_state_dict"])
            self.model.eval()
            self.checkpoint_info = {
                "mode": "fusion_checkpoint",
                "fusion_checkpoint": str(ckpt_path),
                "fusion_type": f_cfg.fusion_type,
                "best_epoch": payload.get("epoch"),
                "best_metric": payload.get("best_metric"),
            }
        elif visual_checkpoint is not None and audio_checkpoint is not None:
            vis_p = Path(visual_checkpoint).expanduser().resolve()
            aud_p = Path(audio_checkpoint).expanduser().resolve()
            vis_payload = load_checkpoint(vis_p, map_location=self.device)
            aud_payload = load_checkpoint(aud_p, map_location=self.device)

            v_cfg = VisualModelConfig(**vis_payload.get("model_config", {})).model_copy(update={"pretrained": False})
            a_cfg = AudioModelConfig(**aud_payload.get("model_config", {})).model_copy(update={"wav2vec2_pretrained": False})
            s_cfg = self.cfg.sync_model
            if sync_checkpoint is not None:
                sync_payload = load_checkpoint(sync_checkpoint, map_location=self.device)
                s_cfg = SyncModelConfig(**sync_payload.get("model_config", {}))

            # Independent-branch mode uses calibrated analytical Late Fusion over trained branches.
            f_cfg = FusionModelConfig(
                fusion_type="late",
                use_sync_branch=sync_checkpoint is not None,
                use_quality_gating=False,
            )
            self.model = MultitaskMultimodalModel(v_cfg, a_cfg, s_cfg, f_cfg).to(self.device)
            self.model.load_pretrained_branches(
                visual_checkpoint=vis_p,
                audio_checkpoint=aud_p,
                sync_checkpoint=sync_checkpoint,
                map_location=self.device,
            )
            self.model.eval()
            self.checkpoint_info = {
                "mode": "independent_branches_late_fusion",
                "visual_checkpoint": str(vis_p),
                "audio_checkpoint": str(aud_p),
                "sync_checkpoint": str(sync_checkpoint) if sync_checkpoint else None,
                "fusion_type": "late",
            }
        else:
            raise FileNotFoundError(
                "No trained checkpoint provided. Supply `fusion_checkpoint` or both "
                "`visual_checkpoint` and `audio_checkpoint`."
            )

    @classmethod
    def from_checkpoints_dir(
        cls,
        checkpoints_dir: Path | str | None = None,
        project_config: ProjectConfig | None = None,
        device: str = "auto",
    ) -> DeepShieldAnalyzer:
        """Auto-discover the best available trained checkpoint(s) under `artifacts/checkpoints/`."""
        cfg = project_config or load_config()
        ckpt_dir = Path(checkpoints_dir) if checkpoints_dir else cfg.paths.checkpoints_dir
        discovered = discover_checkpoints(ckpt_dir)

        if discovered["fusion"]:
            # Prefer RAGMF if present, else concat, else first fusion checkpoint.
            preferred = sorted(
                discovered["fusion"],
                key=lambda p: (
                    0 if "ragmf_full" in p.name.lower() else 1 if "ragmf" in p.name.lower() else 2,
                    p.name,
                ),
            )[0]
            return cls(project_config=cfg, fusion_checkpoint=preferred, device=device)

        if discovered["visual"] and discovered["audio"]:
            return cls(
                project_config=cfg,
                visual_checkpoint=discovered["visual"][0],
                audio_checkpoint=discovered["audio"][0],
                sync_checkpoint=discovered["sync"][0] if discovered["sync"] else None,
                device=device,
            )

        raise FileNotFoundError(
            f"No trained fusion or visual+audio checkpoints found in {ckpt_dir}. "
            "Train models first using deepshield train-visual, train-audio, train-fusion, or run-experiments."
        )

    def analyze(
        self,
        video_path: Path | str,
        compute_gradcam: bool = True,
        compute_windows: bool = True,
        max_gradcam_frames: int = 4,
    ) -> tuple[VideoAnalysisResult, VisualArtifactBundle]:
        """Run complete validation, preprocessing, multimodal inference, and explanations."""
        path = Path(video_path).expanduser().resolve()
        probe = validate_video_file(
            path,
            data_config=self.cfg.data,
            ffmpeg_path=self.cfg.preprocessing.audio.ffmpeg_path,
        )
        vis_in = prepare_video_for_inference(path, probe, self.cfg.preprocessing)
        aud_in = prepare_audio_for_inference(path, self.cfg.preprocessing)

        quality = assess_modality_quality(
            decoded_video=vis_in.decoded,
            extracted_audio=aud_in.extracted,
        )
        q_vec = torch.from_numpy(quality.to_feature_vector()).unsqueeze(0).to(self.device)

        # Build aligned windows
        sync_branch_for_win = (
            self.model.sync_branch
            if (self.model.f_cfg.use_sync_branch or self.checkpoint_info.get("sync_checkpoint"))
            else None
        )
        if compute_windows:
            window_scores, sync_seg = compute_exploratory_window_scores(
                video_timestamps_sec=vis_in.decoded.timestamps_sec,
                mel_timestamps_sec=aud_in.extracted.mel_timestamps_sec,
                scene_frames_tensor=vis_in.scene_frames_tensor,
                log_mel_tensor=aud_in.log_mel_tensor,
                visual_mask_tensor=vis_in.visual_mask_tensor,
                audio_mask_tensor=aud_in.audio_mask_tensor,
                audio_available=aud_in.audio_available,
                preprocessing_config=self.cfg.preprocessing,
                visual_branch=self.model.visual_branch,
                sync_branch=sync_branch_for_win,
                device=self.device,
            )
        else:
            from deepshield.preprocessing.synchronization import align_audio_video_windows

            sync_seg = align_audio_video_windows(
                vis_in.decoded.timestamps_sec,
                aud_in.extracted.mel_timestamps_sec,
                self.cfg.preprocessing.synchronization,
                self.cfg.preprocessing.video,
                self.cfg.preprocessing.audio,
                audio_available=aud_in.audio_available,
            )
            window_scores = []

        max_w = self.cfg.preprocessing.synchronization.max_windows
        exp_w_frames = max(
            1,
            int(
                round(
                    self.cfg.preprocessing.synchronization.window_sec
                    * self.cfg.preprocessing.video.target_fps
                )
            ),
        )
        win_idx_arr = np.full((max_w, exp_w_frames), -1, dtype=np.int64)
        win_mel_arr = np.zeros((max_w, 2), dtype=np.int64)
        win_valid_arr = np.zeros((max_w,), dtype=bool)
        if sync_seg.window_frame_indices.size > 0:
            wc = min(sync_seg.window_frame_indices.shape[0], max_w)
            lc = min(sync_seg.window_frame_indices.shape[1], exp_w_frames)
            win_idx_arr[:wc, :lc] = sync_seg.window_frame_indices[:wc, :lc]
            win_mel_arr[:wc] = sync_seg.window_mel_bounds[:wc]
            win_valid_arr[:wc] = sync_seg.window_valid_mask[:wc]

        with torch.no_grad():
            outputs = self.model(
                scene_frames=vis_in.scene_frames_tensor.to(self.device),
                log_mel=aud_in.log_mel_tensor.to(self.device),
                visual_mask=vis_in.visual_mask_tensor.to(self.device),
                audio_mask=aud_in.audio_mask_tensor.to(self.device),
                quality_vector=q_vec,
                visual_available=torch.tensor([vis_in.visual_available], dtype=torch.bool, device=self.device),
                audio_available=torch.tensor([aud_in.audio_available], dtype=torch.bool, device=self.device),
                window_frame_indices=torch.from_numpy(win_idx_arr).unsqueeze(0).to(self.device),
                window_mel_bounds=torch.from_numpy(win_mel_arr).unsqueeze(0).to(self.device),
                window_valid_mask=torch.from_numpy(win_valid_arr).unsqueeze(0).to(self.device),
            )

        probs_vec = outputs["probs"][0].detach().cpu().numpy()
        pred_cls, pred_id, pred_desc, manip_prob, class_probs = aggregate_prediction_probabilities(probs_vec)

        vis_prob = float(outputs["visual_probs"][0].item())
        aud_prob = float(outputs["audio_probs"][0].item()) if aud_in.audio_available else 0.0
        sync_prob = (
            float(outputs["sync_probs"][0].item())
            if (aud_in.audio_available and self.model.f_cfg.use_sync_branch)
            else 0.0
        )
        gates = outputs["modality_weights"][0].detach().cpu().numpy().tolist()

        # Explainability
        gradcam_res = (
            compute_visual_gradcam(
                self.model.visual_branch,
                vis_in.scene_frames_tensor.to(self.device),
                visual_mask=vis_in.visual_mask_tensor.to(self.device),
                max_frames_to_render=max_gradcam_frames,
            )
            if compute_gradcam
            else None
        )
        audio_exp = compute_audio_explanation(
            log_mel=aud_in.extracted.log_mel,
            audio_model=self.model.audio_branch if aud_in.audio_available else None,
            log_mel_tensor=aud_in.log_mel_tensor.to(self.device) if aud_in.audio_available else None,
            audio_mask_tensor=aud_in.audio_mask_tensor.to(self.device) if aud_in.audio_available else None,
            sample_rate=self.cfg.preprocessing.audio.sample_rate,
            hop_length=self.cfg.preprocessing.audio.hop_length,
        )
        fusion_exp = explain_fusion_decision(
            predicted_class=pred_cls,
            class_probs=class_probs,
            visual_prob=vis_prob,
            audio_prob=aud_prob,
            sync_prob=sync_prob,
            modality_weights=gates,
            visual_available=vis_in.visual_available,
            audio_available=aud_in.audio_available,
            visual_quality=quality.visual_quality_score,
            audio_quality=quality.audio_quality_score,
        )

        meta_summary = VideoMetadataSummary(
            filename=path.name,
            file_size_bytes=path.stat().st_size,
            width=probe.width,
            height=probe.height,
            fps=round(probe.fps, 3),
            duration_sec=round(vis_in.decoded.duration_sec, 3),
            decoded_frames=int(vis_in.decoded.frames.shape[0]),
            has_video=probe.has_video,
            has_audio=aud_in.audio_available,
            video_codec=probe.video_codec,
            audio_codec=probe.audio_codec,
            probe_backend=probe.probe_backend,
        )

        all_warnings = list(dict.fromkeys([*probe.warnings, *vis_in.warnings, *aud_in.warnings]))

        result = VideoAnalysisResult(
            video_metadata=meta_summary,
            predicted_class=pred_cls,
            predicted_class_id=pred_id,
            predicted_description=pred_desc,
            overall_manipulation_prob=manip_prob,
            class_probabilities=class_probs,
            visual_synthetic_prob=round(vis_prob, 4),
            audio_synthetic_prob=round(aud_prob, 4),
            sync_consistency_prob=round(sync_prob, 4),
            modality_weights={
                "visual": round(float(gates[0]), 4),
                "audio": round(float(gates[1]), 4),
                "sync": round(float(gates[2]), 4),
            },
            quality=quality,
            fusion_explanation=fusion_exp,
            audio_band_energy=audio_exp.band_energy_ratios,
            exploratory_windows=window_scores,
            checkpoint_info=self.checkpoint_info,
            warnings=all_warnings,
        )
        artifacts = VisualArtifactBundle(
            scene_crops=vis_in.scene_crops,
            video_timestamps_sec=vis_in.decoded.timestamps_sec,
            gradcam_frame_indices=gradcam_res.frame_indices if gradcam_res else [],
            gradcam_overlays_rgb=gradcam_res.overlays_rgb if gradcam_res else None,
            gradcam_layer_name=gradcam_res.target_layer_name if gradcam_res else None,
            spectrogram_rgb=audio_exp.spectrogram_figure_rgb,
            temporal_saliency=audio_exp.temporal_saliency,
        )
        return result, artifacts
