"""Action/proprioception conditioning and spatiotemporal positional embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn


class ActionProprioConditioner(nn.Module):
    """Projects actions and optional proprioception into latent ViT conditioning tokens."""

    def __init__(
        self,
        embed_dim: int = 384,
        action_dim: int = 2,
        proprio_dim: int = 4,
        num_patches: int = 256,
        max_history: int = 32,
        use_proprio: bool = True,
        proprio_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.action_dim = action_dim
        self.proprio_dim = proprio_dim
        self.num_patches = num_patches
        self.max_history = max_history
        self.use_proprio = use_proprio
        self.proprio_dropout = proprio_dropout

        self.action_mlp = nn.Sequential(
            nn.Linear(action_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.proprio_mlp = nn.Sequential(
            nn.Linear(proprio_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.cond_fuse = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
        )

        # Learnable spatial [1, N_p, D] and temporal [1, T_max, D] embeddings
        self.spatial_pos_embed = nn.Parameter(torch.randn(1, num_patches, embed_dim) * 0.02)
        self.temporal_pos_embed = nn.Parameter(torch.randn(1, max_history, embed_dim) * 0.02)
        self.cls_pos_embed = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.cond_token_embed = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

    def get_spatial_pos(
        self,
        num_tokens: int,
        patch_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Look up spatial positional embeddings, preserving original indices when pruned.

        Args:
            num_tokens: Number of spatial tokens K in current input.
            patch_indices: Optional integer index tensor [K] or [B, K] into [0, num_patches).

        Returns:
            Tensor of shape [1, K, D] or [B, K, D].
        """
        if patch_indices is None:
            if num_tokens == 1:
                return self.cls_pos_embed
            if num_tokens != self.num_patches:
                raise ValueError(
                    f"patch_indices must be provided when num_tokens={num_tokens} != {self.num_patches}"
                )
            return self.spatial_pos_embed

        if patch_indices.ndim == 1:
            return self.spatial_pos_embed[:, patch_indices, :]  # [1, K, D]
        if patch_indices.ndim == 2:
            # Gather per batch item: [B, K, D]
            bsz = patch_indices.shape[0]
            base = self.spatial_pos_embed.expand(bsz, -1, -1)
            idx = patch_indices.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            return torch.gather(base, dim=1, index=idx)
        raise ValueError(f"Expected patch_indices 1D or 2D, got shape {tuple(patch_indices.shape)}")

    def get_temporal_pos(self, seq_len: int) -> torch.Tensor:
        """Return temporal embeddings [1, T, D] for sequence length T."""
        if seq_len > self.max_history:
            raise ValueError(f"Sequence length {seq_len} exceeds max_history={self.max_history}")
        return self.temporal_pos_embed[:, :seq_len, :]

    def forward(
        self,
        patch_tokens: torch.Tensor,
        actions: torch.Tensor,
        proprio: torch.Tensor | None = None,
        patch_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Condition patch tokens and build per-timestep conditioning tokens.

        Args:
            patch_tokens: [B, T, K, D]
            actions: [B, T, D_a]
            proprio: Optional [B, T, D_p]
            patch_indices: Optional [K] or [B, K]

        Returns:
            Tuple of:
              - conditioned_patches: [B, T, K, D]
              - cond_tokens: [B, T, 1, D]
        """
        bsz, seq_len, num_tokens, _ = patch_tokens.shape
        spatial_pos = self.get_spatial_pos(num_tokens, patch_indices=patch_indices)
        if spatial_pos.ndim == 3 and spatial_pos.shape[0] == 1:
            spatial_pos_bt = spatial_pos.unsqueeze(1)  # [1, 1, K, D]
        else:
            spatial_pos_bt = spatial_pos.unsqueeze(1)  # [B, 1, K, D]

        temporal_pos = self.get_temporal_pos(seq_len).unsqueeze(2)  # [1, T, 1, D]

        act_emb = self.action_mlp(actions)  # [B, T, D]
        if self.use_proprio and proprio is not None:
            pro_emb = self.proprio_mlp(proprio)  # [B, T, D]
            if self.training and self.proprio_dropout > 0.0:
                keep_prob = 1.0 - self.proprio_dropout
                drop_mask = torch.bernoulli(
                    torch.full((bsz, seq_len, 1), keep_prob, device=pro_emb.device, dtype=pro_emb.dtype)
                )
                pro_emb = pro_emb * drop_mask / max(keep_prob, 1e-6)
            combined_cond = act_emb + pro_emb
        else:
            combined_cond = act_emb

        cond_proj = self.cond_fuse(combined_cond)  # [B, T, D]
        conditioned_patches = patch_tokens + spatial_pos_bt + temporal_pos + cond_proj.unsqueeze(2)

        cond_token = (
            cond_proj + self.get_temporal_pos(seq_len) + self.cond_token_embed
        ).unsqueeze(2)  # [B, T, 1, D]
        return conditioned_patches, cond_token
