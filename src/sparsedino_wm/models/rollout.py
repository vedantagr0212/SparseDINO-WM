"""Batched open-loop latent imagination rollout engine with configurable patch pruning."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sparsedino_wm.models.dynamics_vit import CausalDynamicsViT
from sparsedino_wm.models.pruning import PatchPruner, estimate_transformer_flops


@dataclass
class RolloutResult:
    """Outputs from batched open-loop latent imagination."""

    imagined_patches: torch.Tensor  # [N_cand, H + 1, K, D] (includes initial z_0 at index 0)
    imagined_proprio: torch.Tensor | None  # [N_cand, H + 1, D_p]
    goal_tokens: torch.Tensor | None  # [N_cand, K, D]
    patch_indices: torch.Tensor | None  # [N_cand, K]
    num_tokens: int
    pruning_mode: str
    flops_estimate: int


class LatentRolloutEngine:
    """Runs batched open-loop imagination over candidate action sequences [N, H, D_a]."""

    def __init__(self, model: CausalDynamicsViT) -> None:
        self.model = model

    def imagine(
        self,
        z_0: torch.Tensor,
        action_seqs: torch.Tensor,
        proprio_0: torch.Tensor | None = None,
        cls_0: torch.Tensor | None = None,
        goal_patches: torch.Tensor | None = None,
        goal_cls: torch.Tensor | None = None,
        pruning_mode: str = "spatial_prune",
        pruning_ratio: float = 0.40,
        pruning_strategy: str = "hybrid",
        no_grad: bool = True,
    ) -> RolloutResult:
        """Autoregressively unroll N candidate action sequences from initial latent state z_0.

        Args:
            z_0: Initial patch tokens [N_p, D] or [1, N_p, D] or [N_cand, N_p, D].
            action_seqs: Candidate action sequences [N_cand, H, D_a].
            proprio_0: Optional initial proprioception [D_p] or [1, D_p] or [N_cand, D_p].
            cls_0: Optional CLS token [D] or [1, D] or [N_cand, D] for cls_only baseline.
            goal_patches: Optional goal patch tokens [N_p, D] or [1, N_p, D].
            goal_cls: Optional goal CLS token [D] or [1, D].
            pruning_mode: One of {'dense', 'spatial_prune', 'cls_only'}.
            pruning_ratio: Fraction of patches pruned in 'spatial_prune' mode.
            pruning_strategy: Token scoring heuristic.
            no_grad: Disable autograd during inference/MPC planning.
        """
        if action_seqs.ndim != 3:
            raise ValueError(f"Expected action_seqs [N_cand, H, D_a], got {tuple(action_seqs.shape)}")

        n_cand, horizon, _ = action_seqs.shape
        device = action_seqs.device

        if z_0.ndim == 2:
            z_init = z_0.unsqueeze(0)
        elif z_0.ndim == 3:
            z_init = z_0
        else:
            raise ValueError(f"Expected z_0 [N_p, D] or [B, N_p, D], got {tuple(z_0.shape)}")
        z_init = z_init.to(device)

        g_patches: torch.Tensor | None = None
        if goal_patches is not None:
            g_patches = goal_patches.unsqueeze(0) if goal_patches.ndim == 2 else goal_patches
            g_patches = g_patches.to(device)

        c_init: torch.Tensor | None = None
        if cls_0 is not None:
            c_init = cls_0.unsqueeze(0) if cls_0.ndim == 1 else cls_0
            c_init = c_init.to(device)

        g_cls: torch.Tensor | None = None
        if goal_cls is not None:
            g_cls = goal_cls.unsqueeze(0) if goal_cls.ndim == 1 else goal_cls
            g_cls = g_cls.to(device)

        pruner = PatchPruner(
            mode=pruning_mode,
            pruning_ratio=pruning_ratio,
            strategy=pruning_strategy,
        )
        # Prune once on the initial frame/goal pair before expanding across N candidates
        pruned = pruner.prune(
            patch_tokens=z_init,
            cls_tokens=c_init,
            goal_patches=g_patches,
            goal_cls=g_cls,
        )

        z_start = pruned.tokens
        if z_start.shape[0] == 1 and n_cand > 1:
            z_start = z_start.expand(n_cand, -1, -1)

        goal_out = pruned.goal_tokens
        if goal_out is not None and goal_out.shape[0] == 1 and n_cand > 1:
            goal_out = goal_out.expand(n_cand, -1, -1)

        patch_idx = pruned.patch_indices
        if patch_idx is not None and patch_idx.shape[0] == 1 and n_cand > 1:
            patch_idx = patch_idx.expand(n_cand, -1)

        p_start: torch.Tensor | None = None
        if proprio_0 is not None:
            p_tmp = proprio_0.unsqueeze(0) if proprio_0.ndim == 1 else proprio_0
            p_start = p_tmp.to(device)
            if p_start.shape[0] == 1 and n_cand > 1:
                p_start = p_start.expand(n_cand, -1)

        ctx = torch.no_grad() if no_grad else torch.enable_grad()
        max_hist = self.model.conditioner.max_history
        total_flops = 0

        with ctx:
            z_hist = z_start.unsqueeze(1)  # [N_cand, 1, K, D]
            p_hist = p_start.unsqueeze(1) if p_start is not None else None

            for step in range(horizon):
                a_hist = action_seqs[:, : step + 1, :]
                if z_hist.shape[1] > max_hist:
                    z_in = z_hist[:, -max_hist:]
                    a_in = a_hist[:, -max_hist:]
                    p_in = p_hist[:, -max_hist:] if p_hist is not None else None
                else:
                    z_in = z_hist
                    a_in = a_hist
                    p_in = p_hist

                out = self.model(
                    patch_tokens=z_in,
                    actions=a_in,
                    proprio=p_in,
                    patch_indices=patch_idx,
                )
                total_flops += n_cand * estimate_transformer_flops(
                    num_tokens=pruned.num_tokens,
                    seq_len=z_in.shape[1],
                    embed_dim=self.model.embed_dim,
                    depth=self.model.depth,
                )
                next_z = out.pred_patches[:, -1:, :, :]
                z_hist = torch.cat([z_hist, next_z], dim=1)
                if p_hist is not None and out.pred_proprio is not None:
                    next_p = out.pred_proprio[:, -1:, :]
                    p_hist = torch.cat([p_hist, next_p], dim=1)

        return RolloutResult(
            imagined_patches=z_hist,
            imagined_proprio=p_hist,
            goal_tokens=goal_out,
            patch_indices=patch_idx,
            num_tokens=pruned.num_tokens,
            pruning_mode=pruning_mode,
            flops_estimate=total_flops,
        )
