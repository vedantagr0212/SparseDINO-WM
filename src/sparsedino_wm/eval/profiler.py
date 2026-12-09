"""Warmup-adjusted CEM/MPPI trajectory optimization latency and peak VRAM profiler."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from sparsedino_wm.models.dynamics_vit import CausalDynamicsViT
from sparsedino_wm.models.pruning import compute_keep_count, estimate_transformer_flops
from sparsedino_wm.models.rollout import LatentRolloutEngine
from sparsedino_wm.planning.cem import CEMConfig, CEMPlanner
from sparsedino_wm.planning.costs import LatentCostConfig
from sparsedino_wm.planning.mppi import MPPIConfig, MPPIPlanner


@dataclass
class LatencyProfileEntry:
    """Latency, FLOPs, and peak VRAM summary for one pruning setting."""

    planner_type: str
    pruning_mode: str
    pruning_ratio: float
    tokens_used: int
    p50_ms: float
    p95_ms: float
    mean_ms: float
    speedup_vs_dense: float
    latency_reduction_pct: float
    estimated_step_flops: int
    peak_vram_mb: float


def profile_planner_latency(
    model: CausalDynamicsViT,
    planner_type: str = "cem",
    horizon: int = 8,
    num_samples: int = 32,
    num_elites: int = 8,
    num_iters: int = 3,
    warmup_runs: int = 2,
    profile_runs: int = 5,
    modes: list[tuple[str, float]] | None = None,
    output_path: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark CEM/MPPI latency (p50/p95 ms/step) and VRAM across pruning configurations."""
    model.eval()
    device = next(model.parameters()).device
    configs = modes or [
        ("dense", 0.0),
        ("spatial_prune", 0.20),
        ("spatial_prune", 0.40),
        ("spatial_prune", 0.60),
        ("cls_only", 0.0),
    ]

    z_0 = torch.randn(1, model.num_patches, model.embed_dim, device=device)
    p_0 = torch.randn(1, model.proprio_dim, device=device)
    cls_0 = z_0.mean(dim=1)
    goal_p = torch.randn(1, model.num_patches, model.embed_dim, device=device)
    goal_cls = goal_p.mean(dim=1)

    engine = LatentRolloutEngine(model)
    cost_cfg = LatentCostConfig()
    entries: list[LatencyProfileEntry] = []
    dense_p50: float | None = None

    for mode, ratio in configs:
        if planner_type == "cem":
            planner: CEMPlanner | MPPIPlanner = CEMPlanner(
                CEMConfig(
                    horizon=horizon,
                    action_dim=model.action_dim,
                    num_samples=num_samples,
                    num_elites=min(num_elites, num_samples),
                    num_iters=num_iters,
                    pruning_mode=mode,
                    pruning_ratio=ratio,
                ),
                rollout_engine=engine,
                cost_cfg=cost_cfg,
                seed=seed,
            )
        else:
            planner = MPPIPlanner(
                MPPIConfig(
                    horizon=horizon,
                    action_dim=model.action_dim,
                    num_samples=num_samples,
                    num_iters=num_iters,
                    pruning_mode=mode,
                    pruning_ratio=ratio,
                ),
                rollout_engine=engine,
                cost_cfg=cost_cfg,
                seed=seed,
            )

        for _ in range(warmup_runs):
            planner.plan(z_0=z_0, goal_patches=goal_p, proprio_0=p_0, cls_0=cls_0, goal_cls=goal_cls)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        latencies: list[float] = []
        for _ in range(profile_runs):
            t0 = time.perf_counter()
            planner.plan(z_0=z_0, goal_patches=goal_p, proprio_0=p_0, cls_0=cls_0, goal_cls=goal_cls)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies.append((time.perf_counter() - t0) * 1000.0)

        lat_t = torch.tensor(latencies, dtype=torch.float32)
        p50 = float(torch.quantile(lat_t, 0.50).item())
        p95 = float(torch.quantile(lat_t, 0.95).item())
        mean_ms = float(lat_t.mean().item())
        peak_vram = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else 0.0
        )

        if mode == "dense" or dense_p50 is None:
            dense_p50 = p50
        speedup = dense_p50 / max(p50, 1e-6)
        reduction_pct = (1.0 - p50 / max(dense_p50, 1e-6)) * 100.0

        tokens_used = (
            1
            if mode == "cls_only"
            else (model.num_patches if mode == "dense" else compute_keep_count(model.num_patches, ratio))
        )
        flops = num_samples * num_iters * estimate_transformer_flops(
            num_tokens=tokens_used,
            seq_len=min(horizon, model.conditioner.max_history),
            embed_dim=model.embed_dim,
            depth=model.depth,
        )

        entries.append(
            LatencyProfileEntry(
                planner_type=planner_type,
                pruning_mode=mode,
                pruning_ratio=ratio,
                tokens_used=tokens_used,
                p50_ms=p50,
                p95_ms=p95,
                mean_ms=mean_ms,
                speedup_vs_dense=speedup,
                latency_reduction_pct=reduction_pct,
                estimated_step_flops=flops,
                peak_vram_mb=peak_vram,
            )
        )

    payload: dict[str, Any] = {
        "device": str(device),
        "planner_type": planner_type,
        "horizon": horizon,
        "num_samples": num_samples,
        "num_iters": num_iters,
        "entries": [asdict(e) for e in entries],
    }

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload
