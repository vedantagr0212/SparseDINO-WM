"""Open-loop rollout-drift diagnostics measuring cosine decay and L2 drift across horizons."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from sparsedino_wm.models.dynamics_vit import CausalDynamicsViT
from sparsedino_wm.models.rollout import LatentRolloutEngine


@dataclass
class DriftHorizonPoint:
    """Single horizon step metrics for open-loop latent rollout drift."""

    horizon: int
    cosine_similarity: float
    l2_error: float
    beyond_alert_horizon: bool
    compounding_drift_flagged: bool


@dataclass
class DriftReport:
    """Complete horizon-sweep drift diagnostic report."""

    pruning_mode: str
    pruning_ratio: float
    max_horizon: int
    alert_horizon: int
    cosine_decay_threshold: float
    first_threshold_breach_horizon: int | None
    post_alert_mean_cosine: float
    points: list[DriftHorizonPoint]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pruning_mode": self.pruning_mode,
            "pruning_ratio": self.pruning_ratio,
            "max_horizon": self.max_horizon,
            "alert_horizon": self.alert_horizon,
            "cosine_decay_threshold": self.cosine_decay_threshold,
            "first_threshold_breach_horizon": self.first_threshold_breach_horizon,
            "post_alert_mean_cosine": self.post_alert_mean_cosine,
            "points": [asdict(p) for p in self.points],
        }

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target


@torch.no_grad()
def analyze_rollout_drift(
    model: CausalDynamicsViT,
    patch_tokens: torch.Tensor,
    actions: torch.Tensor,
    proprio: torch.Tensor | None = None,
    max_horizon: int = 24,
    alert_horizon: int = 12,
    cosine_decay_threshold: float = 0.75,
    pruning_mode: str = "spatial_prune",
    pruning_ratio: float = 0.40,
) -> DriftReport:
    """Sweep open-loop rollout horizons and quantify H > 12 cosine decay & compounding L2 drift.

    Args:
        model: Trained CausalDynamicsViT.
        patch_tokens: Ground-truth encoded sequence [B, T, N_p, D] (T >= 2).
        actions: Ground-truth action sequence [B, T, D_a].
        proprio: Optional proprioception [B, T, D_p].
        max_horizon: Maximum horizon H to sweep (if T - 1 < max_horizon, sweeps up to T - 1
            or pads synthetic horizon checks up to min(max_horizon, T - 1)).
        alert_horizon: Horizon threshold (default 12) past which compounding drift is flagged.
        cosine_decay_threshold: Minimum healthy latent cosine similarity.
        pruning_mode: Token reduction mode {'dense', 'spatial_prune', 'cls_only'}.
        pruning_ratio: Pruning ratio for 'spatial_prune'.
    """
    model.eval()
    seq_len = patch_tokens.shape[1]
    if seq_len < 2:
        raise ValueError(f"Expected patch_tokens length >= 2, got {seq_len}")

    effective_h = min(max_horizon, seq_len - 1)
    engine = LatentRolloutEngine(model)
    z_0 = patch_tokens[:, 0]  # [B, N_p, D]
    p_0 = proprio[:, 0] if proprio is not None else None
    act_seq = actions[:, :effective_h]

    rollout = engine.imagine(
        z_0=z_0,
        action_seqs=act_seq,
        proprio_0=p_0,
        cls_0=z_0.mean(dim=1),
        goal_patches=patch_tokens[:, effective_h],
        goal_cls=patch_tokens[:, effective_h].mean(dim=1),
        pruning_mode=pruning_mode,
        pruning_ratio=pruning_ratio,
        no_grad=True,
    )

    # Align ground truth to the exact spatial indices retained by pruning (or CLS pooled)
    points: list[DriftHorizonPoint] = []
    breach_h: int | None = None
    post_alert_cos: list[float] = []

    for h in range(1, effective_h + 1):
        pred_h = rollout.imagined_patches[:, h]  # [B, K, D]
        true_full = patch_tokens[:, h].to(pred_h.device)
        if pruning_mode == "cls_only":
            true_h = true_full.mean(dim=1, keepdim=True)
        elif rollout.patch_indices is not None:
            idx = rollout.patch_indices.unsqueeze(-1).expand(-1, -1, true_full.shape[-1])
            true_h = torch.gather(true_full, dim=1, index=idx)
        else:
            true_h = true_full

        cos_val = float(F.cosine_similarity(pred_h, true_h, dim=-1).mean().item())
        l2_val = float(torch.sqrt(((pred_h - true_h) ** 2).mean()).item())
        beyond = h > alert_horizon
        flagged = beyond and (cos_val < cosine_decay_threshold)

        if cos_val < cosine_decay_threshold and breach_h is None:
            breach_h = h
        if beyond:
            post_alert_cos.append(cos_val)

        points.append(
            DriftHorizonPoint(
                horizon=h,
                cosine_similarity=cos_val,
                l2_error=l2_val,
                beyond_alert_horizon=beyond,
                compounding_drift_flagged=flagged,
            )
        )

    post_mean = sum(post_alert_cos) / len(post_alert_cos) if post_alert_cos else (
        points[-1].cosine_similarity if points else 0.0
    )

    return DriftReport(
        pruning_mode=pruning_mode,
        pruning_ratio=pruning_ratio,
        max_horizon=effective_h,
        alert_horizon=alert_horizon,
        cosine_decay_threshold=cosine_decay_threshold,
        first_threshold_breach_horizon=breach_h,
        post_alert_mean_cosine=post_mean,
        points=points,
    )
