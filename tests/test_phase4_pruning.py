"""Phase 4 Verification Gate: token count assertions, spatial index preservation, CPU rollout speedup."""

from __future__ import annotations

import time

import torch

from sparsedino_wm.models.dynamics_vit import CausalDynamicsViT
from sparsedino_wm.models.pruning import PatchPruner, index_to_grid_coords
from sparsedino_wm.models.rollout import LatentRolloutEngine
from sparsedino_wm.planning.costs import LatentCostConfig, compute_latent_cost
from sparsedino_wm.utils.seeding import seed_everything


def test_pruning_token_counts_256_154_1() -> None:
    """Verify dense=256, spatial_prune(0.40)=154, and cls_only=1 exact token counts."""
    seed_everything(42)
    patches = torch.randn(2, 256, 384)
    cls_tok = torch.randn(2, 384)
    goal_patches = torch.randn(2, 256, 384)
    goal_cls = torch.randn(2, 384)

    res_dense = PatchPruner(mode="dense").prune(
        patches, cls_tokens=cls_tok, goal_patches=goal_patches, goal_cls=goal_cls
    )
    assert res_dense.num_tokens == 256
    assert res_dense.tokens.shape == (2, 256, 384)

    res_40 = PatchPruner(mode="spatial_prune", pruning_ratio=0.40, strategy="hybrid").prune(
        patches, cls_tokens=cls_tok, goal_patches=goal_patches, goal_cls=goal_cls
    )
    assert res_40.num_tokens == 154
    assert res_40.tokens.shape == (2, 154, 384)
    assert res_40.goal_tokens is not None and res_40.goal_tokens.shape == (2, 154, 384)
    assert res_40.patch_indices is not None and res_40.patch_indices.shape == (2, 154)

    res_cls = PatchPruner(mode="cls_only").prune(
        patches, cls_tokens=cls_tok, goal_patches=goal_patches, goal_cls=goal_cls
    )
    assert res_cls.num_tokens == 1
    assert res_cls.tokens.shape == (2, 1, 384)
    assert res_cls.goal_tokens is not None and res_cls.goal_tokens.shape == (2, 1, 384)
    assert res_cls.patch_indices is None


def test_pruned_tokens_preserve_exact_spatial_positional_embeddings() -> None:
    """Pruned tokens retain exact original 2D spatial embeddings rather than shifting indices 0..153."""
    seed_everything(42)
    model = CausalDynamicsViT(embed_dim=64, depth=2, num_heads=4, max_history=8, num_patches=256)
    patches = torch.randn(2, 256, 64)
    goal = torch.randn(2, 256, 64)

    pruned = PatchPruner(mode="spatial_prune", pruning_ratio=0.40).prune(
        patches, goal_patches=goal
    )
    assert pruned.patch_indices is not None

    pos_pruned = model.conditioner.get_spatial_pos(
        pruned.num_tokens, patch_indices=pruned.patch_indices
    )
    full_pos = model.conditioner.spatial_pos_embed.expand(2, -1, -1)

    for b in range(2):
        idx_b = pruned.patch_indices[b]
        assert torch.allclose(pos_pruned[b], full_pos[b, idx_b])
        rows, cols = index_to_grid_coords(idx_b, grid_size=16)
        assert torch.equal(rows * 16 + cols, idx_b)


def test_batched_rollout_flops_latency_and_finite_costs() -> None:
    """spatial_prune(0.40) executes fewer FLOPs & lower CPU latency than dense with finite costs."""
    seed_everything(42)
    model = CausalDynamicsViT(
        embed_dim=192,
        depth=3,
        num_heads=6,
        max_history=10,
        action_dim=2,
        proprio_dim=4,
        num_patches=256,
    )
    model.eval()
    engine = LatentRolloutEngine(model)

    z_0 = torch.randn(1, 256, 192)
    p_0 = torch.randn(1, 4)
    cls_0 = z_0.mean(dim=1)
    goal_p = torch.randn(1, 256, 192)
    goal_cls = goal_p.mean(dim=1)
    action_seqs = torch.randn(32, 6, 2)

    # Warmup
    _ = engine.imagine(z_0, action_seqs[:4], p_0, cls_0, goal_p, goal_cls, pruning_mode="dense")
    _ = engine.imagine(z_0, action_seqs[:4], p_0, cls_0, goal_p, goal_cls, pruning_mode="spatial_prune")

    t0 = time.perf_counter()
    dense_res = engine.imagine(
        z_0, action_seqs, p_0, cls_0, goal_p, goal_cls, pruning_mode="dense"
    )
    dense_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    sparse_res = engine.imagine(
        z_0, action_seqs, p_0, cls_0, goal_p, goal_cls, pruning_mode="spatial_prune", pruning_ratio=0.40
    )
    sparse_time = time.perf_counter() - t1

    cls_res = engine.imagine(
        z_0, action_seqs, p_0, cls_0, goal_p, goal_cls, pruning_mode="cls_only"
    )

    assert dense_res.num_tokens == 256
    assert sparse_res.num_tokens == 154
    assert cls_res.num_tokens == 1

    assert sparse_res.flops_estimate < dense_res.flops_estimate
    assert sparse_time < dense_time, f"Expected sparse ({sparse_time:.4f}s) < dense ({dense_time:.4f}s)"

    cost_cfg = LatentCostConfig(cost_type="l2_cosine", terminal_only=True)
    for res in (dense_res, sparse_res, cls_res):
        assert res.goal_tokens is not None
        costs = compute_latent_cost(res.imagined_patches, res.goal_tokens, res.imagined_proprio, cfg=cost_cfg)
        assert costs.shape == (32,)
        assert torch.isfinite(costs).all()
