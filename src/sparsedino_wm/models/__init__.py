"""Model components for SparseDINO-WM."""

from __future__ import annotations

from sparsedino_wm.models.conditioning import ActionProprioConditioner
from sparsedino_wm.models.dynamics_vit import CausalDynamicsViT, DynamicsOutput
from sparsedino_wm.models.encoder import (
    BaseVisionEncoder,
    FrozenDINOv2Encoder,
    MockDINOv2Encoder,
    build_encoder,
)
from sparsedino_wm.models.losses import LossBreakdown, compute_dynamics_loss
from sparsedino_wm.models.pruning import (
    PatchPruner,
    PrunedTokens,
    compute_keep_count,
    estimate_transformer_flops,
    index_to_grid_coords,
)
from sparsedino_wm.models.rollout import LatentRolloutEngine, RolloutResult

__all__ = [
    "ActionProprioConditioner",
    "BaseVisionEncoder",
    "CausalDynamicsViT",
    "DynamicsOutput",
    "FrozenDINOv2Encoder",
    "LatentRolloutEngine",
    "LossBreakdown",
    "MockDINOv2Encoder",
    "PatchPruner",
    "PrunedTokens",
    "RolloutResult",
    "build_encoder",
    "compute_dynamics_loss",
    "compute_keep_count",
    "estimate_transformer_flops",
    "index_to_grid_coords",
]
