"""Grad-CAM spatial explainability for DeepShield visual CNN encoders."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GradCAMResult:
    """Grad-CAM heatmaps and RGB overlays for selected scene frames."""

    frame_indices: list[int]
    heatmaps: np.ndarray  # float32 [K, H, W] in [0, 1]
    overlays_rgb: np.ndarray  # uint8 [K, H, W, 3]
    target_layer_name: str


def _find_last_conv_layer(module: nn.Module) -> tuple[str, nn.Conv2d]:
    """Locate the final `nn.Conv2d` layer inside a visual backbone."""
    for name, layer in reversed(list(module.named_modules())):
        if isinstance(layer, nn.Conv2d):
            return name, layer
    raise ValueError("No nn.Conv2d layer found inside visual backbone for Grad-CAM.")


def _overlay_heatmap_on_rgb(rgb_uint8: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    h, w = rgb_uint8.shape[:2]
    hm_resized = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    hm_resized = np.clip(hm_resized, 0.0, 1.0)
    hm_uint8 = np.uint8(255 * hm_resized)
    cmap_bgr = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    cmap_rgb = cv2.cvtColor(cmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb_uint8.astype(np.float32) + alpha * cmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def compute_visual_gradcam(
    visual_model: nn.Module,
    scene_frames: torch.Tensor,
    visual_mask: torch.Tensor | None = None,
    max_frames_to_render: int = 4,
) -> GradCAMResult | None:
    """Compute Grad-CAM heatmaps on representative valid scene frames.

    Expects `scene_frames` of shape `[1, T, 3, H, W]` in `[0, 1]`.
    Returns `None` when no valid frames exist or backbone lacks Conv2d layers.
    """
    if scene_frames.ndim != 5 or scene_frames.shape[0] != 1:
        raise ValueError("compute_visual_gradcam expects scene_frames of shape [1, T, 3, H, W].")

    if not hasattr(visual_model, "encoder") or not hasattr(visual_model.encoder, "backbone"):
        return None

    backbone: nn.Module = visual_model.encoder.backbone
    try:
        layer_name, target_layer = _find_last_conv_layer(backbone)
    except ValueError:
        return None

    n_frames = scene_frames.shape[1]
    if visual_mask is None:
        valid_indices = list(range(n_frames))
    else:
        valid_indices = torch.nonzero(visual_mask[0].bool(), as_tuple=False).flatten().tolist()

    if not valid_indices:
        return None

    # Sample up to `max_frames_to_render` evenly spaced valid indices to keep inference fast.
    if len(valid_indices) > max_frames_to_render:
        pick = np.linspace(0, len(valid_indices) - 1, num=max_frames_to_render, dtype=int)
        selected_indices = [valid_indices[int(i)] for i in pick]
    else:
        selected_indices = valid_indices

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _fwd_hook(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        activations.append(out)

    def _bwd_hook(_mod: nn.Module, _grad_in: tuple[torch.Tensor, ...], grad_out: tuple[torch.Tensor, ...]) -> None:
        gradients.append(grad_out[0])

    was_training = visual_model.training
    visual_model.eval()
    h_fwd = target_layer.register_forward_hook(_fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(_bwd_hook)

    try:
        sel_frames = scene_frames[:, selected_indices].detach().clone().requires_grad_(True)
        sel_mask = torch.ones((1, len(selected_indices)), dtype=torch.bool, device=scene_frames.device)

        with torch.enable_grad():
            visual_model.zero_grad(set_to_none=True)
            out = visual_model(sel_frames, visual_mask=sel_mask)
            score = out["logits"].sum()
            score.backward()

        if not activations or not gradients:
            return None

        acts = activations[0].detach()  # [K, C, H_f, W_f]
        grads = gradients[0].detach()  # [K, C, H_f, W_f]
        weights = grads.mean(dim=(2, 3), keepdim=True)  # [K, C, 1, 1]
        cam = F.relu((weights * acts).sum(dim=1))  # [K, H_f, W_f]

        heatmaps_list: list[np.ndarray] = []
        overlays_list: list[np.ndarray] = []
        h_img, w_img = scene_frames.shape[-2:]

        for k, f_idx in enumerate(selected_indices):
            hm = cam[k].cpu().numpy()
            max_v = float(hm.max())
            if max_v > 1e-8:
                hm = hm / max_v
            else:
                hm = np.zeros_like(hm, dtype=np.float32)

            hm_up = cv2.resize(hm.astype(np.float32), (w_img, h_img), interpolation=cv2.INTER_CUBIC)
            hm_up = np.clip(hm_up, 0.0, 1.0).astype(np.float32)

            rgb = (
                scene_frames[0, f_idx]
                .detach()
                .cpu()
                .clamp(0.0, 1.0)
                .permute(1, 2, 0)
                .numpy()
                * 255.0
            ).astype(np.uint8)
            overlay = _overlay_heatmap_on_rgb(rgb, hm_up)
            heatmaps_list.append(hm_up)
            overlays_list.append(overlay)

        return GradCAMResult(
            frame_indices=selected_indices,
            heatmaps=np.stack(heatmaps_list, axis=0),
            overlays_rgb=np.stack(overlays_list, axis=0),
            target_layer_name=layer_name,
        )
    finally:
        h_fwd.remove()
        h_bwd.remove()
        visual_model.zero_grad(set_to_none=True)
        visual_model.train(was_training)
