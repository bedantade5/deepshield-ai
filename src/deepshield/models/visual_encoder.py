"""Visual CNN scene frame encoders and frame-level synthetic video classifier."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepshield.config import VisualModelConfig
from deepshield.utils.logger import get_logger

logger = get_logger(__name__)


class SeparableConv2d(nn.Module):
    """Depthwise separable 2D convolution used in Xception-style architectures."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=bias,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class _XceptionBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if (stride != 1 or in_channels != out_channels)
            else nn.Identity()
        )
        self.body = nn.Sequential(
            nn.ReLU(inplace=False),
            SeparableConv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
            SeparableConv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.MaxPool2d(kernel_size=3, stride=stride, padding=1) if stride > 1 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x) + self.skip(x)


class BuiltinXceptionNet(nn.Module):
    """Pure-PyTorch Xception-inspired backbone for visual scene feature extraction."""

    def __init__(self, out_features: int = 512) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            _XceptionBlock(64, 128, stride=2),
            _XceptionBlock(128, 256, stride=2),
            _XceptionBlock(256, 384, stride=2),
            _XceptionBlock(384, out_features, stride=2),
        )
        self.exit_conv = nn.Sequential(
            SeparableConv2d(out_features, out_features, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_features),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.exit_conv(x)
        return self.pool(x).flatten(1)


class _MBConvBlock(nn.Module):
    """Inverted residual block with Squeeze-and-Excitation (EfficientNet-style)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expand_ratio: int = 4,
        stride: int = 1,
    ) -> None:
        super().__init__()
        hidden = in_channels * expand_ratio
        self.use_residual = stride == 1 and in_channels == out_channels

        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.extend(
                [
                    nn.Conv2d(in_channels, hidden, kernel_size=1, bias=False),
                    nn.BatchNorm2d(hidden),
                    nn.SiLU(inplace=True),
                ]
            )
        layers.extend(
            [
                nn.Conv2d(hidden, hidden, kernel_size=3, stride=stride, padding=1, groups=hidden, bias=False),
                nn.BatchNorm2d(hidden),
                nn.SiLU(inplace=True),
            ]
        )
        self.conv = nn.Sequential(*layers)
        se_dim = max(4, in_channels // 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden, se_dim, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(se_dim, hidden, kernel_size=1),
            nn.Sigmoid(),
        )
        self.project = nn.Sequential(
            nn.Conv2d(hidden, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        out = out * self.se(out)
        out = self.project(out)
        if self.use_residual:
            out = out + x
        return out


class BuiltinEfficientNet(nn.Module):
    """Pure-PyTorch EfficientNet-style MBConv backbone."""

    def __init__(self, out_features: int = 512) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.stages = nn.Sequential(
            _MBConvBlock(32, 48, expand_ratio=2, stride=2),
            _MBConvBlock(48, 96, expand_ratio=4, stride=2),
            _MBConvBlock(96, 192, expand_ratio=4, stride=2),
            _MBConvBlock(192, 320, expand_ratio=4, stride=2),
        )
        self.head = nn.Sequential(
            nn.Conv2d(320, out_features, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_features),
            nn.SiLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stages(x)
        x = self.head(x)
        return self.pool(x).flatten(1)


def build_visual_backbone(
    backbone_name: str = "xception",
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> tuple[nn.Module, int, str]:
    """Build a visual feature extractor backbone, returning `(module, feat_dim, resolved_name)`."""
    name = backbone_name.strip().lower()

    if not name.startswith("builtin_"):
        try:
            import timm  # type: ignore

            model = timm.create_model(
                name,
                pretrained=pretrained,
                num_classes=0,
                global_pool="avg",
            )
            feat_dim = int(model.num_features)
            if freeze_backbone:
                for p in model.parameters():
                    p.requires_grad = False
            return model, feat_dim, f"timm:{name}"
        except ImportError:
            logger.info("`timm` not installed; checking torchvision or built-in backbone for %r.", name)
        except Exception as exc:
            logger.warning("timm.create_model(%r) failed (%s); falling back.", name, exc)

        if "efficientnet" in name:
            try:
                import torchvision.models as tv_models  # type: ignore

                tv_fn = getattr(tv_models, name, tv_models.efficientnet_b0)
                weights = "DEFAULT" if pretrained else None
                tv_model = tv_fn(weights=weights)
                feat_dim = int(tv_model.classifier[-1].in_features)
                tv_model.classifier = nn.Identity()
                if freeze_backbone:
                    for p in tv_model.parameters():
                        p.requires_grad = False
                return tv_model, feat_dim, f"torchvision:{name}"
            except ImportError:
                pass
            except Exception as exc:
                logger.warning("torchvision efficientnet failed (%s); falling back to built-in.", exc)

    if pretrained and not name.startswith("builtin_"):
        logger.warning(
            "Pretrained external weights unavailable for %r without `timm`/`torchvision`; "
            "using built-in PyTorch backbone initialized from scratch.",
            backbone_name,
        )

    if "efficientnet" in name:
        builtin: nn.Module = BuiltinEfficientNet(out_features=512)
        resolved = "builtin_efficientnet"
    else:
        builtin = BuiltinXceptionNet(out_features=512)
        resolved = "builtin_xception"

    if freeze_backbone:
        for p in builtin.parameters():
            p.requires_grad = False
    return builtin, 512, resolved


class VisualFrameEncoder(nn.Module):
    """Extracts projected per-frame visual embeddings `[B, T, D]` from `[B, T, 3, H, W]`."""

    def __init__(self, config: VisualModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or VisualModelConfig()
        self.backbone, raw_dim, self.resolved_backbone = build_visual_backbone(
            backbone_name=self.cfg.backbone,
            pretrained=self.cfg.pretrained,
            freeze_backbone=self.cfg.freeze_backbone,
        )
        self.projector = nn.Sequential(
            nn.Linear(raw_dim, self.cfg.embedding_dim),
            nn.LayerNorm(self.cfg.embedding_dim),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
        )
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def _encode_flat_frames(self, flat_frames: torch.Tensor) -> torch.Tensor:
        normed = (flat_frames - self.mean) / self.std
        chunk = max(1, int(self.cfg.frame_chunk_size))
        if normed.shape[0] <= chunk:
            raw_feats = self.backbone(normed)
        else:
            parts = [self.backbone(normed[i : i + chunk]) for i in range(0, normed.shape[0], chunk)]
            raw_feats = torch.cat(parts, dim=0)
        return self.projector(raw_feats)

    def forward(
        self,
        scene_frames: torch.Tensor,
        visual_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode `[B, T, 3, H, W]` (or `[B, 3, H, W]`) scene tensors into `[B, T, D]` embeddings."""
        single_frame = scene_frames.ndim == 4
        if single_frame:
            scene_frames = scene_frames.unsqueeze(1)

        bsz, n_frames, channels, height, width = scene_frames.shape
        if visual_mask is None:
            flat = scene_frames.reshape(bsz * n_frames, channels, height, width)
            emb = self._encode_flat_frames(flat).reshape(bsz, n_frames, self.cfg.embedding_dim)
        else:
            flat_mask = visual_mask.reshape(-1).bool()
            emb_flat = torch.zeros(
                (bsz * n_frames, self.cfg.embedding_dim),
                dtype=scene_frames.dtype,
                device=scene_frames.device,
            )
            if bool(flat_mask.any()):
                flat_all = scene_frames.reshape(bsz * n_frames, channels, height, width)
                valid_feats = self._encode_flat_frames(flat_all[flat_mask])
                emb_flat = emb_flat.to(dtype=valid_feats.dtype)
                emb_flat[flat_mask] = valid_feats
            emb = emb_flat.reshape(bsz, n_frames, self.cfg.embedding_dim)

        return emb.squeeze(1) if single_frame else emb


class FrameVisualClassifier(nn.Module):
    """Frame-level CNN synthetic video detector with masked temporal mean pooling."""

    def __init__(self, config: VisualModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = config or VisualModelConfig()
        self.encoder = VisualFrameEncoder(self.cfg)
        self.classifier = nn.Linear(self.cfg.embedding_dim, 1)

    def forward(
        self,
        scene_frames: torch.Tensor,
        visual_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if scene_frames.ndim == 4:
            scene_frames = scene_frames.unsqueeze(1)
        bsz, n_frames = scene_frames.shape[:2]

        if visual_mask is None:
            visual_mask = torch.ones((bsz, n_frames), dtype=torch.bool, device=scene_frames.device)

        frame_emb = self.encoder(scene_frames, visual_mask=visual_mask)  # [B, T, D]
        frame_logits = self.classifier(frame_emb)  # [B, T, 1]

        mask_f = visual_mask.to(dtype=frame_emb.dtype).unsqueeze(-1)  # [B, T, 1]
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        clip_emb = (frame_emb * mask_f).sum(dim=1) / denom  # [B, D]
        clip_logits = (frame_logits * mask_f).sum(dim=1) / denom  # [B, 1]

        return {
            "logits": clip_logits,
            "probs": torch.sigmoid(clip_logits),
            "embeddings": clip_emb,
            "frame_embeddings": frame_emb,
            "frame_logits": frame_logits,
        }
