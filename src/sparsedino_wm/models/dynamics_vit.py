"""Strictly block-causal spatiotemporal ViT latent dynamics predictor."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from sparsedino_wm.models.conditioning import ActionProprioConditioner


@dataclass
class DynamicsOutput:
    """Next-step latent patch and proprioception predictions."""

    pred_patches: torch.Tensor  # [B, T, K, D] predicting z_{t+1}
    pred_proprio: torch.Tensor | None  # [B, T, D_p] predicting p_{t+1}
    attn_weights: torch.Tensor | None = None


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention supporting explicit block-causal masks."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=True)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: torch.Tensor,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run masked self-attention on flattened [B, T*M, D] sequence.

        Args:
            x: [B, L, D]
            causal_mask: Boolean mask [L, L] where True indicates allowed attention.
            return_attn: Whether to return averaged head attention weights.
        """
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, L, d]
        q, k, v = qkv[0], qkv[1], qkv[2]

        if not return_attn:
            attn_mask = causal_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, L, L]
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
            )
            out = out.transpose(1, 2).reshape(bsz, seq_len, dim)
            return self.proj_drop(self.proj(out)), None

        scale = self.head_dim**-0.5
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        scores = scores.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_drop(weights)
        out = torch.matmul(weights, v).transpose(1, 2).reshape(bsz, seq_len, dim)
        return self.proj_drop(self.proj(out)), weights


class CausalTransformerBlock(nn.Module):
    """Pre-LN Transformer block with block-causal spatiotemporal attention."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = CausalSelfAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: torch.Tensor,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        attn_out, weights = self.attn(self.norm1(x), causal_mask=causal_mask, return_attn=return_attn)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, weights


def build_block_causal_mask(
    num_steps: int,
    tokens_per_step: int,
    device: torch.device,
) -> torch.Tensor:
    """Build [T*M, T*M] boolean mask where step t attends only to steps <= t."""
    step_causal = torch.tril(torch.ones((num_steps, num_steps), dtype=torch.bool, device=device))
    block_ones = torch.ones((tokens_per_step, tokens_per_step), dtype=torch.bool, device=device)
    return torch.kron(step_causal, block_ones)


class CausalDynamicsViT(nn.Module):
    """Action-conditioned causal ViT predicting next-step latent patch tokens & proprioception."""

    def __init__(
        self,
        embed_dim: int = 384,
        depth: int = 4,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        max_history: int = 16,
        action_dim: int = 2,
        proprio_dim: int = 4,
        num_patches: int = 256,
        use_proprio: bool = True,
        proprio_dropout: float = 0.0,
        predict_proprio: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.action_dim = action_dim
        self.proprio_dim = proprio_dim
        self.num_patches = num_patches
        self.use_proprio = use_proprio
        self.predict_proprio = predict_proprio

        self.conditioner = ActionProprioConditioner(
            embed_dim=embed_dim,
            action_dim=action_dim,
            proprio_dim=proprio_dim,
            num_patches=num_patches,
            max_history=max_history,
            use_proprio=use_proprio,
            proprio_dropout=proprio_dropout,
        )
        self.blocks = nn.ModuleList(
            [
                CausalTransformerBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.patch_head = nn.Linear(embed_dim, embed_dim)
        self.proprio_head = nn.Linear(embed_dim, proprio_dim) if predict_proprio else None

    def forward(
        self,
        patch_tokens: torch.Tensor,
        actions: torch.Tensor,
        proprio: torch.Tensor | None = None,
        patch_indices: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> DynamicsOutput:
        """Predict next-step latent states (z_{t+1}, p_{t+1}) causally for each timestep t.

        Args:
            patch_tokens: [B, T, K, D]
            actions: [B, T, D_a]
            proprio: Optional [B, T, D_p]
            patch_indices: Optional [K] or [B, K] original spatial indices
            return_attn: Whether to return final layer attention weights
        """
        bsz, seq_len, num_tokens, dim = patch_tokens.shape
        cond_patches, cond_tok = self.conditioner(
            patch_tokens=patch_tokens,
            actions=actions,
            proprio=proprio,
            patch_indices=patch_indices,
        )
        # Concatenate spatial patch tokens and conditioning token per timestep: [B, T, K+1, D]
        step_tokens = torch.cat([cond_patches, cond_tok], dim=2)
        tokens_per_step = num_tokens + 1
        flat_tokens = step_tokens.reshape(bsz, seq_len * tokens_per_step, dim)

        causal_mask = build_block_causal_mask(
            num_steps=seq_len,
            tokens_per_step=tokens_per_step,
            device=flat_tokens.device,
        )

        last_attn: torch.Tensor | None = None
        h = flat_tokens
        for idx, block in enumerate(self.blocks):
            want_attn = return_attn and (idx == len(self.blocks) - 1)
            h, attn = block(h, causal_mask=causal_mask, return_attn=want_attn)
            if want_attn:
                last_attn = attn

        h = self.norm(h).reshape(bsz, seq_len, tokens_per_step, dim)
        h_patches = h[:, :, :num_tokens, :]
        h_cond = h[:, :, num_tokens, :]

        # Residual prediction in frozen DINOv2 latent space
        pred_patches = patch_tokens + self.patch_head(h_patches)

        pred_proprio: torch.Tensor | None = None
        if self.proprio_head is not None:
            delta_p = self.proprio_head(h_cond)
            if proprio is not None and self.use_proprio:
                pred_proprio = proprio + delta_p
            else:
                pred_proprio = delta_p

        return DynamicsOutput(
            pred_patches=pred_patches,
            pred_proprio=pred_proprio,
            attn_weights=last_attn,
        )
