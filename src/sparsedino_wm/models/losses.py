"""Latent dynamics losses: 1-step teacher-forced MSE, multi-step rollout MSE, and cosine tracking."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from sparsedino_wm.models.dynamics_vit import CausalDynamicsViT


@dataclass
class LossBreakdown:
    """Structured training/evaluation loss breakdown."""

    total_loss: torch.Tensor
    step1_latent_mse: float
    rollout_latent_mse: float
    proprio_mse: float
    cosine_sim: float


def compute_dynamics_loss(
    model: CausalDynamicsViT,
    patch_tokens: torch.Tensor,
    actions: torch.Tensor,
    proprio: torch.Tensor | None = None,
    rollout_horizon: int = 3,
    rollout_loss_weight: float = 0.5,
    proprio_loss_weight: float = 0.1,
    patch_indices: torch.Tensor | None = None,
) -> LossBreakdown:
    """Compute teacher-forced 1-step + multi-step autoregressive latent dynamics loss.

    Args:
        model: CausalDynamicsViT instance.
        patch_tokens: [B, T, K, D] where T >= 2.
        actions: [B, T, D_a].
        proprio: Optional [B, T, D_p].
        rollout_horizon: Number of autoregressive steps for rollout loss.
        rollout_loss_weight: Weight of multi-step autoregressive MSE.
        proprio_loss_weight: Weight of proprioception MSE if enabled.
        patch_indices: Optional spatial patch indices [K] or [B, K].
    """
    seq_len = patch_tokens.shape[1]
    if seq_len < 2:
        raise ValueError(f"Expected sequence length >= 2, got {seq_len}")

    out = model(
        patch_tokens=patch_tokens[:, :-1],
        actions=actions[:, :-1],
        proprio=proprio[:, :-1] if proprio is not None else None,
        patch_indices=patch_indices,
    )
    target_patches = patch_tokens[:, 1:]
    step1_mse = F.mse_loss(out.pred_patches, target_patches)

    cos_sim = F.cosine_similarity(
        out.pred_patches.detach(),
        target_patches.detach(),
        dim=-1,
    ).mean()

    total_loss = step1_mse

    proprio_mse_val = 0.0
    if out.pred_proprio is not None and proprio is not None and proprio_loss_weight > 0.0:
        p_mse = F.mse_loss(out.pred_proprio, proprio[:, 1:])
        total_loss = total_loss + proprio_loss_weight * p_mse
        proprio_mse_val = float(p_mse.detach().item())

    effective_horizon = min(rollout_horizon, seq_len - 1)
    rollout_mse_val = 0.0
    if effective_horizon >= 2 and rollout_loss_weight > 0.0:
        # Autoregressive rollout starting from z_0 (keeping sliding window within max_history)
        max_hist = model.conditioner.max_history
        z_hist = patch_tokens[:, :1]  # [B, 1, K, D]
        p_hist = proprio[:, :1] if proprio is not None else None
        rollout_losses: list[torch.Tensor] = []

        for step in range(effective_horizon):
            a_hist = actions[:, : step + 1]
            if z_hist.shape[1] > max_hist:
                z_in = z_hist[:, -max_hist:]
                a_in = a_hist[:, -max_hist:]
                p_in = p_hist[:, -max_hist:] if p_hist is not None else None
            else:
                z_in = z_hist
                a_in = a_hist
                p_in = p_hist

            step_out = model(
                patch_tokens=z_in,
                actions=a_in,
                proprio=p_in,
                patch_indices=patch_indices,
            )
            next_z = step_out.pred_patches[:, -1:, :, :]
            rollout_losses.append(F.mse_loss(next_z.squeeze(1), patch_tokens[:, step + 1]))

            z_hist = torch.cat([z_hist, next_z], dim=1)
            if p_hist is not None and step_out.pred_proprio is not None:
                next_p = step_out.pred_proprio[:, -1:, :]
                p_hist = torch.cat([p_hist, next_p], dim=1)

        rollout_mse = torch.stack(rollout_losses).mean()
        total_loss = total_loss + rollout_loss_weight * rollout_mse
        rollout_mse_val = float(rollout_mse.detach().item())

    return LossBreakdown(
        total_loss=total_loss,
        step1_latent_mse=float(step1_mse.detach().item()),
        rollout_latent_mse=rollout_mse_val,
        proprio_mse=proprio_mse_val,
        cosine_sim=float(cos_sim.item()),
    )
