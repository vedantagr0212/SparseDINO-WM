"""Goal-conditioned latent terminal and trajectory cost functions for MPC."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class LatentCostConfig:
    """Configuration for goal-conditioned latent trajectory costs."""

    cost_type: str = "l2_cosine"  # {'l2', 'cosine', 'l2_cosine'}
    terminal_only: bool = True
    cosine_weight: float = 0.25
    proprio_weight: float = 0.1
    discount: float = 0.95


def compute_latent_cost(
    imagined_patches: torch.Tensor,
    goal_tokens: torch.Tensor,
    imagined_proprio: torch.Tensor | None = None,
    goal_proprio: torch.Tensor | None = None,
    cfg: LatentCostConfig | None = None,
) -> torch.Tensor:
    """Compute per-candidate goal-reaching cost [N_cand] from imagined latent trajectories.

    Args:
        imagined_patches: [N_cand, H + 1, K, D] (or [N_cand, H, K, D]).
        goal_tokens: [N_cand, K, D] or [1, K, D] or [K, D].
        imagined_proprio: Optional [N_cand, H + 1, D_p].
        goal_proprio: Optional [N_cand, D_p] or [1, D_p] or [D_p].
        cfg: LatentCostConfig controlling L2/cosine/proprio/discount weights.
    """
    cost_cfg = cfg if cfg is not None else LatentCostConfig()
    if imagined_patches.ndim != 4:
        raise ValueError(
            f"Expected imagined_patches [N_cand, T, K, D], got {tuple(imagined_patches.shape)}"
        )

    n_cand, t_len, num_tokens, dim = imagined_patches.shape
    if goal_tokens.ndim == 2:
        g = goal_tokens.unsqueeze(0).expand(n_cand, -1, -1)
    elif goal_tokens.ndim == 3:
        g = goal_tokens.expand(n_cand, -1, -1) if goal_tokens.shape[0] == 1 else goal_tokens
    else:
        raise ValueError(f"Expected goal_tokens [K, D] or [N, K, D], got {tuple(goal_tokens.shape)}")

    if g.shape[1:] != (num_tokens, dim):
        raise ValueError(
            f"Goal token shape {tuple(g.shape)} does not match imagined patches {(n_cand, num_tokens, dim)}"
        )

    if cost_cfg.terminal_only:
        pred_seq = imagined_patches[:, -1:, :, :]  # [N_cand, 1, K, D]
        weights = torch.ones((1,), device=imagined_patches.device, dtype=imagined_patches.dtype)
    else:
        # Exclude t=0 initial observation if H >= 1
        pred_seq = imagined_patches[:, 1:, :, :] if t_len > 1 else imagined_patches
        steps = pred_seq.shape[1]
        exponents = torch.arange(steps - 1, -1, -1, device=imagined_patches.device, dtype=imagined_patches.dtype)
        weights = cost_cfg.discount ** exponents
        weights = weights / weights.sum()

    g_seq = g.unsqueeze(1).expand_as(pred_seq)  # [N_cand, S, K, D]

    l2_dist = ((pred_seq - g_seq) ** 2).mean(dim=(-2, -1))  # [N_cand, S]
    cos_dist = 1.0 - F.cosine_similarity(pred_seq, g_seq, dim=-1).mean(dim=-1)  # [N_cand, S]

    if cost_cfg.cost_type == "l2":
        step_cost = l2_dist
    elif cost_cfg.cost_type == "cosine":
        step_cost = cos_dist
    elif cost_cfg.cost_type == "l2_cosine":
        step_cost = l2_dist + cost_cfg.cosine_weight * cos_dist
    else:
        raise ValueError(f"Unsupported cost_type: {cost_cfg.cost_type}")

    total_cost = (step_cost * weights.unsqueeze(0)).sum(dim=1)  # [N_cand]

    if (
        cost_cfg.proprio_weight > 0.0
        and imagined_proprio is not None
        and goal_proprio is not None
    ):
        gp = goal_proprio.to(device=imagined_proprio.device, dtype=imagined_proprio.dtype)
        if gp.ndim == 1:
            gp = gp.unsqueeze(0).expand(n_cand, -1)
        elif gp.ndim == 2 and gp.shape[0] == 1:
            gp = gp.expand(n_cand, -1)
        p_term = imagined_proprio[:, -1, :]
        p_dist = ((p_term - gp) ** 2).mean(dim=-1)
        total_cost = total_cost + cost_cfg.proprio_weight * p_dist

    if not torch.isfinite(total_cost).all():
        raise FloatingPointError("Non-finite values encountered in latent planning cost.")

    return total_cost
