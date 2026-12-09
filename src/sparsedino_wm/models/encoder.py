"""Frozen DINOv2 ViT-S/14 visual patch-token extractor and deterministic CPU mock encoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from omegaconf import DictConfig

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class EncodedFeatures:
    """Output container holding frozen spatial patch tokens and global CLS token."""

    patch_tokens: torch.Tensor  # [..., N_p, D]
    cls_tokens: torch.Tensor  # [..., D]


class BaseVisionEncoder(nn.Module):
    """Frozen vision backbone extracting spatial patch tokens + CLS without pixel decoding."""

    img_mean: torch.Tensor
    img_std: torch.Tensor

    def __init__(self, embed_dim: int = 384, num_patches: int = 256, image_size: int = 224) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_patches = num_patches
        self.image_size = image_size
        self.register_buffer(
            "img_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "img_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def freeze_backbone(self) -> None:
        """Lock all parameters to non-trainable eval mode."""
        for param in self.parameters():
            param.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> BaseVisionEncoder:
        """Enforce permanent eval mode even if a caller invokes .train(True)."""
        del mode
        return super().train(False)

    def _preprocess(self, frames: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
        """Normalize [0, 1] frames and flatten leading batch/time dimensions."""
        if frames.ndim == 4:
            leading_shape: tuple[int, ...] = (frames.shape[0],)
            flat = frames
        elif frames.ndim == 5:
            bsz, t_len = frames.shape[:2]
            leading_shape = (bsz, t_len)
            flat = frames.reshape(bsz * t_len, *frames.shape[2:])
        else:
            raise ValueError(f"Expected frames [B, 3, H, W] or [B, T, 3, H, W], got {tuple(frames.shape)}")

        flat = flat.float()
        if flat.max() > 1.5:
            flat = flat / 255.0
        mean = self.img_mean.to(device=flat.device, dtype=flat.dtype)
        std = self.img_std.to(device=flat.device, dtype=flat.dtype)
        flat = (flat - mean) / std
        return flat, leading_shape

    def _encode_flat(self, flat_frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    @torch.no_grad()
    def forward(self, frames: torch.Tensor) -> EncodedFeatures:
        super().train(False)
        flat, leading = self._preprocess(frames)
        patches, cls_tok = self._encode_flat(flat)
        if len(leading) == 2:
            bsz, t_len = leading
            patches = patches.reshape(bsz, t_len, self.num_patches, self.embed_dim)
            cls_tok = cls_tok.reshape(bsz, t_len, self.embed_dim)
        return EncodedFeatures(patch_tokens=patches, cls_tokens=cls_tok)


class MockDINOv2Encoder(BaseVisionEncoder):
    """Lightweight deterministic CPU encoder mimicking ViT-S/14 (256x384 patches + 384 CLS)."""

    pos_embed: torch.Tensor

    def __init__(
        self,
        embed_dim: int = 384,
        patch_size: int = 14,
        image_size: int = 224,
        seed: int = 42,
    ) -> None:
        grid = image_size // patch_size
        super().__init__(embed_dim=embed_dim, num_patches=grid * grid, image_size=image_size)
        self.patch_size = patch_size
        self.grid_size = grid

        gen = torch.Generator().manual_seed(seed)
        self.patch_embed = nn.Conv2d(
            in_channels=3,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=True,
        )
        self.token_mix = nn.Linear(embed_dim, embed_dim, bias=True)
        self.norm = nn.LayerNorm(embed_dim)

        with torch.no_grad():
            nn.init.normal_(self.patch_embed.weight, mean=0.0, std=0.05, generator=gen)
            if self.patch_embed.bias is not None:
                nn.init.zeros_(self.patch_embed.bias)
            nn.init.normal_(self.token_mix.weight, mean=0.0, std=0.05, generator=gen)
            if self.token_mix.bias is not None:
                nn.init.zeros_(self.token_mix.bias)

        # Deterministic sinusoidal 2D positional signature so spatial patch identity is distinct
        gy, gx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, grid),
            torch.linspace(-1.0, 1.0, grid),
            indexing="ij",
        )
        pos_base = torch.zeros(1, grid * grid, embed_dim)
        pos_base[0, :, 0] = gx.reshape(-1) * 0.1
        pos_base[0, :, 1] = gy.reshape(-1) * 0.1
        self.register_buffer("pos_embed", pos_base, persistent=True)

        self.freeze_backbone()

    def _encode_flat(self, flat_frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.patch_embed(flat_frames)  # [N, D, G, G]
        patches = feat.flatten(2).transpose(1, 2)  # [N, N_p, D]
        patches = torch.tanh(self.token_mix(patches))
        patches = self.norm(patches + self.pos_embed.to(patches.device, patches.dtype))
        cls_tok = patches.mean(dim=1)
        return patches, cls_tok


class FrozenDINOv2Encoder(BaseVisionEncoder):
    """Frozen DINOv2 ViT-S/14 extractor using torch.hub or timm."""

    def __init__(
        self,
        model_name: str = "dinov2_vits14",
        repo: str = "facebookresearch/dinov2",
        pretrained: bool = True,
        embed_dim: int = 384,
        num_patches: int = 256,
        image_size: int = 224,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__(embed_dim=embed_dim, num_patches=num_patches, image_size=image_size)
        self.model_name = model_name
        if backbone is not None:
            self.backbone: Any = backbone
        else:
            self.backbone = torch.hub.load(repo, model_name, pretrained=pretrained)
        self.freeze_backbone()

    def _encode_flat(self, flat_frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.backbone.forward_features(flat_frames)
        if isinstance(out, dict):
            patches = out["x_norm_patchtokens"]
            cls_tok = out["x_norm_clstoken"]
        else:
            # Fallback if a timm-style tensor [N, 1+N_p, D] is returned
            cls_tok = out[:, 0]
            patches = out[:, 1:]
        return patches, cls_tok


def build_encoder(cfg: DictConfig | dict[str, Any], seed: int = 42) -> BaseVisionEncoder:
    """Construct a frozen vision encoder from Hydra config."""
    enc_cfg = cfg.get("encoder", cfg) if isinstance(cfg, dict) else getattr(cfg, "encoder", cfg)
    enc_type = str(enc_cfg.get("type", "mock") if isinstance(enc_cfg, dict) else enc_cfg.type)
    embed_dim = int(enc_cfg.get("embed_dim", 384) if isinstance(enc_cfg, dict) else enc_cfg.embed_dim)
    image_size = int(enc_cfg.get("image_size", 224) if isinstance(enc_cfg, dict) else enc_cfg.image_size)

    if enc_type == "mock":
        patch_size = int(
            enc_cfg.get("patch_size", 14) if isinstance(enc_cfg, dict) else enc_cfg.patch_size
        )
        return MockDINOv2Encoder(
            embed_dim=embed_dim,
            patch_size=patch_size,
            image_size=image_size,
            seed=seed,
        )

    if enc_type == "dinov2":
        model_name = str(
            enc_cfg.get("model_name", "dinov2_vits14")
            if isinstance(enc_cfg, dict)
            else enc_cfg.model_name
        )
        repo = str(
            enc_cfg.get("repo", "facebookresearch/dinov2")
            if isinstance(enc_cfg, dict)
            else enc_cfg.repo
        )
        pretrained = bool(
            enc_cfg.get("pretrained", True)
            if isinstance(enc_cfg, dict)
            else enc_cfg.pretrained
        )
        num_patches = int(
            enc_cfg.get("num_patches", 256)
            if isinstance(enc_cfg, dict)
            else enc_cfg.num_patches
        )
        return FrozenDINOv2Encoder(
            model_name=model_name,
            repo=repo,
            pretrained=pretrained,
            embed_dim=embed_dim,
            num_patches=num_patches,
            image_size=image_size,
        )

    raise ValueError(f"Unknown encoder type: {enc_type}")
