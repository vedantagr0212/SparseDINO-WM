"""Spatial patch-token pruning (dense, 40% spatial pruning, CLS-only) with index preservation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class PrunedTokens:
    """Result of applying spatial token reduction to latent patch/CLS representations."""

    tokens: torch.Tensor  # [B, K, D] or [B, T, K, D]
    goal_tokens: torch.Tensor | None  # [B, K, D]
    patch_indices: torch.Tensor | None  # [B, K] original spatial indices in [0, N_p), None for cls_only
    scores: torch.Tensor | None  # [B, N_p] salience scores when computed
    mode: str
    num_tokens: int


def compute_keep_count(total_patches: int, pruning_ratio: float) -> int:
    """Compute exact retained token count (e.g., 256 with ratio=0.40 -> 154)."""
    if not 0.0 <= pruning_ratio < 1.0:
        raise ValueError(f"pruning_ratio must be in [0.0, 1.0), got {pruning_ratio}")
    keep = int(round(total_patches * (1.0 - pruning_ratio)))
    return max(1, min(total_patches, keep))


def index_to_grid_coords(indices: torch.Tensor, grid_size: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Map flattened patch indices [0..grid_size^2-1] back to original 2D (row, col) coords."""
    rows = torch.div(indices, grid_size, rounding_mode="floor")
    cols = indices % grid_size
    return rows, cols


def estimate_transformer_flops(
    num_tokens: int,
    seq_len: int,
    embed_dim: int,
    depth: int,
    mlp_ratio: float = 4.0,
) -> int:
    """Estimate forward FLOPs (2 * MACs) for CausalDynamicsViT over (K + 1) tokens/step."""
    total_seq = seq_len * (num_tokens + 1)
    qkv_proj = 3 * total_seq * embed_dim * embed_dim
    out_proj = total_seq * embed_dim * embed_dim
    attn_qk_av = 2 * total_seq * total_seq * embed_dim
    mlp_hidden = int(embed_dim * mlp_ratio)
    mlp_flops = 2 * total_seq * embed_dim * mlp_hidden
    per_block = 2 * (qkv_proj + out_proj + attn_qk_av + mlp_flops)
    return int(depth * per_block)


class PatchPruner:
    """Unified token-reduction module supporting dense, spatial_prune, and cls_only modes."""

    def __init__(
        self,
        mode: str = "spatial_prune",
        pruning_ratio: float = 0.40,
        strategy: str = "hybrid",
        grid_size: int = 16,
    ) -> None:
        if mode not in {"dense", "spatial_prune", "cls_only"}:
            raise ValueError(f"Unsupported pruning mode: {mode}")
        if strategy not in {"attention_norm", "motion_salience", "goal_relevance", "hybrid"}:
            raise ValueError(f"Unsupported pruning strategy: {strategy}")
        self.mode = mode
        self.pruning_ratio = pruning_ratio
        self.strategy = strategy
        self.grid_size = grid_size

    def score_patches(
        self,
        patch_tokens: torch.Tensor,
        goal_patches: torch.Tensor | None = None,
        prev_patches: torch.Tensor | None = None,
        attn_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score spatial patches [B, N_p, D] for salience and goal relevance."""
        if patch_tokens.ndim != 3:
            raise ValueError(f"Expected patch_tokens [B, N_p, D], got {tuple(patch_tokens.shape)}")

        norm_score: torch.Tensor = patch_tokens.norm(dim=-1)  # [B, N_p]
        norm_score = norm_score / (norm_score.max(dim=-1, keepdim=True).values + 1e-6)

        if attn_weights is not None:
            # attn_weights expected [B, H, L, L] or [B, N_p]; take column importance
            if attn_weights.ndim == 4:
                n_p = patch_tokens.shape[1]
                attn_imp = attn_weights.mean(dim=1).mean(dim=-2)[:, -n_p:]
            else:
                attn_imp = attn_weights
            attn_imp = attn_imp / (attn_imp.max(dim=-1, keepdim=True).values + 1e-6)
            norm_score = norm_score * 0.5 + attn_imp * 0.5

        motion_score = torch.zeros_like(norm_score)
        if prev_patches is not None:
            motion_score = (patch_tokens - prev_patches).norm(dim=-1)
            motion_score = motion_score / (motion_score.max(dim=-1, keepdim=True).values + 1e-6)

        goal_score = torch.zeros_like(norm_score)
        if goal_patches is not None:
            # Patches with highest divergence or semantic energy relative to goal need tracking
            diff_norm = (patch_tokens - goal_patches).norm(dim=-1)
            cos_salience = 1.0 - F.cosine_similarity(patch_tokens, goal_patches, dim=-1).abs()
            goal_score = 0.7 * diff_norm + 0.3 * cos_salience
            goal_score = goal_score / (goal_score.max(dim=-1, keepdim=True).values + 1e-6)

        # Hybrid score combines feature norm, motion delta, and goal discrepancy
        hybrid_score: torch.Tensor = 0.4 * norm_score + 0.3 * motion_score + 0.3 * goal_score
        if self.strategy == "attention_norm":
            return norm_score
        if self.strategy == "motion_salience":
            return motion_score if prev_patches is not None else norm_score
        if self.strategy == "goal_relevance":
            return goal_score if goal_patches is not None else norm_score
        return hybrid_score

    def prune(
        self,
        patch_tokens: torch.Tensor,
        cls_tokens: torch.Tensor | None = None,
        goal_patches: torch.Tensor | None = None,
        goal_cls: torch.Tensor | None = None,
        prev_patches: torch.Tensor | None = None,
        attn_weights: torch.Tensor | None = None,
    ) -> PrunedTokens:
        """Reduce [B, N_p, D] or [B, T, N_p, D] tokens while preserving spatial index metadata."""
        has_time = patch_tokens.ndim == 4
        if has_time:
            bsz, seq_len, n_p, dim = patch_tokens.shape
            ref_patches = patch_tokens[:, -1]
            ref_prev = patch_tokens[:, -2] if seq_len >= 2 else prev_patches
        elif patch_tokens.ndim == 3:
            bsz, n_p, dim = patch_tokens.shape
            seq_len = 1
            ref_patches = patch_tokens
            ref_prev = prev_patches
        else:
            raise ValueError(f"Expected 3D or 4D patch_tokens, got {tuple(patch_tokens.shape)}")

        device = patch_tokens.device

        if self.mode == "cls_only":
            if cls_tokens is not None:
                pooled = cls_tokens.unsqueeze(-2)  # [B, 1, D] or [B, T, 1, D]
            else:
                pooled = patch_tokens.mean(dim=-2, keepdim=True)
            goal_out: torch.Tensor | None = None
            if goal_cls is not None:
                goal_out = goal_cls.unsqueeze(1) if goal_cls.ndim == 2 else goal_cls
            elif goal_patches is not None:
                goal_out = goal_patches.mean(dim=-2, keepdim=True)
            return PrunedTokens(
                tokens=pooled,
                goal_tokens=goal_out,
                patch_indices=None,
                scores=None,
                mode=self.mode,
                num_tokens=1,
            )

        if self.mode == "dense" or self.pruning_ratio == 0.0:
            indices = torch.arange(n_p, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
            return PrunedTokens(
                tokens=patch_tokens,
                goal_tokens=goal_patches,
                patch_indices=indices,
                scores=None,
                mode="dense" if self.mode == "dense" else self.mode,
                num_tokens=n_p,
            )

        # spatial_prune: select top-K patches and sort indices to preserve spatial ordering
        keep_k = compute_keep_count(n_p, self.pruning_ratio)
        scores = self.score_patches(
            ref_patches,
            goal_patches=goal_patches,
            prev_patches=ref_prev,
            attn_weights=attn_weights,
        )
        topk_idx = torch.topk(scores, k=keep_k, dim=-1, largest=True, sorted=False).indices
        sorted_idx, _ = torch.sort(topk_idx, dim=-1)  # [B, K]

        if has_time:
            gather_idx = sorted_idx.view(bsz, 1, keep_k, 1).expand(-1, seq_len, -1, dim)
            pruned_tokens = torch.gather(patch_tokens, dim=2, index=gather_idx)
        else:
            gather_idx = sorted_idx.view(bsz, keep_k, 1).expand(-1, -1, dim)
            pruned_tokens = torch.gather(patch_tokens, dim=1, index=gather_idx)

        pruned_goal: torch.Tensor | None = None
        if goal_patches is not None:
            g_b = goal_patches.shape[0]
            idx_for_goal = sorted_idx if g_b == bsz else sorted_idx[:1].expand(g_b, -1)
            g_gather = idx_for_goal.unsqueeze(-1).expand(-1, -1, dim)
            pruned_goal = torch.gather(goal_patches, dim=1, index=g_gather)

        return PrunedTokens(
            tokens=pruned_tokens,
            goal_tokens=pruned_goal,
            patch_indices=sorted_idx,
            scores=scores,
            mode=self.mode,
            num_tokens=keep_k,
        )
