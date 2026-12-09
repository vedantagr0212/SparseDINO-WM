"""Cross-Entropy Method (CEM) trajectory optimizer with in-loop patch-token pruning."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from sparsedino_wm.models.rollout import LatentRolloutEngine
from sparsedino_wm.planning.costs import LatentCostConfig, compute_latent_cost

RolloutCostFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class CEMConfig:
    """Configuration for batched Cross-Entropy Method trajectory optimization."""

    horizon: int = 8
    action_dim: int = 2
    num_samples: int = 64
    num_elites: int = 8
    num_iters: int = 4
    momentum: float = 0.1
    init_std: float = 0.5
    min_std: float = 0.05
    action_low: float = -1.0
    action_high: float = 1.0
    pruning_mode: str = "spatial_prune"
    pruning_ratio: float = 0.40
    pruning_strategy: str = "hybrid"


@dataclass
class PlanResult:
    """Planned action trajectory and optimizer diagnostics."""

    action_seq: torch.Tensor  # [H, D_a]
    best_cost: float
    best_cost_history: list[float]
    mean_cost_history: list[float]
    latency_ms: float
    num_tokens: int


class CEMPlanner:
    """Batched receding-horizon CEM optimizer over latent world-model rollouts."""

    def __init__(
        self,
        cfg: CEMConfig,
        rollout_engine: LatentRolloutEngine | None = None,
        cost_cfg: LatentCostConfig | None = None,
        seed: int = 42,
    ) -> None:
        if cfg.num_elites > cfg.num_samples:
            raise ValueError(
                f"num_elites ({cfg.num_elites}) cannot exceed num_samples ({cfg.num_samples})"
            )
        self.cfg = cfg
        self.rollout_engine = rollout_engine
        self.cost_cfg = cost_cfg if cost_cfg is not None else LatentCostConfig()
        self._generator = torch.Generator().manual_seed(seed)
        self._warm_mean: torch.Tensor | None = None

    def reset(self) -> None:
        """Clear warm-start trajectory buffer at episode boundaries."""
        self._warm_mean = None

    def shift_warm_start(self, steps: int = 1) -> None:
        """Shift nominal action mean left by executed steps for receding-horizon MPC."""
        if self._warm_mean is None:
            return
        if steps >= self.cfg.horizon:
            self._warm_mean = None
            return
        tail = torch.zeros(
            (steps, self.cfg.action_dim),
            device=self._warm_mean.device,
            dtype=self._warm_mean.dtype,
        )
        self._warm_mean = torch.cat([self._warm_mean[steps:], tail], dim=0)

    def _build_cost_fn(
        self,
        z_0: torch.Tensor,
        goal_patches: torch.Tensor,
        proprio_0: torch.Tensor | None = None,
        goal_proprio: torch.Tensor | None = None,
        cls_0: torch.Tensor | None = None,
        goal_cls: torch.Tensor | None = None,
    ) -> tuple[RolloutCostFn, dict[str, int]]:
        if self.rollout_engine is None:
            raise RuntimeError("CEMPlanner requires either rollout_engine or explicit cost_fn.")
        engine = self.rollout_engine
        meta = {"num_tokens": 0}

        def _cost_fn(action_seqs: torch.Tensor) -> torch.Tensor:
            rollout = engine.imagine(
                z_0=z_0,
                action_seqs=action_seqs,
                proprio_0=proprio_0,
                cls_0=cls_0,
                goal_patches=goal_patches,
                goal_cls=goal_cls,
                pruning_mode=self.cfg.pruning_mode,
                pruning_ratio=self.cfg.pruning_ratio,
                pruning_strategy=self.cfg.pruning_strategy,
                no_grad=True,
            )
            meta["num_tokens"] = rollout.num_tokens
            if rollout.goal_tokens is None:
                raise RuntimeError("RolloutResult is missing goal_tokens.")
            return compute_latent_cost(
                imagined_patches=rollout.imagined_patches,
                goal_tokens=rollout.goal_tokens,
                imagined_proprio=rollout.imagined_proprio,
                goal_proprio=goal_proprio,
                cfg=self.cost_cfg,
            )

        return _cost_fn, meta

    @torch.no_grad()
    def plan(
        self,
        z_0: torch.Tensor | None = None,
        goal_patches: torch.Tensor | None = None,
        proprio_0: torch.Tensor | None = None,
        goal_proprio: torch.Tensor | None = None,
        cls_0: torch.Tensor | None = None,
        goal_cls: torch.Tensor | None = None,
        cost_fn: RolloutCostFn | None = None,
        device: torch.device | str = "cpu",
    ) -> PlanResult:
        """Optimize an action sequence [H, D_a] via iterative elite refitting."""
        t_start = time.perf_counter()
        target_device = z_0.device if z_0 is not None else torch.device(device)

        meta = {"num_tokens": 0}
        if cost_fn is None:
            if z_0 is None or goal_patches is None:
                raise ValueError("z_0 and goal_patches are required when cost_fn is None.")
            eval_fn, meta = self._build_cost_fn(
                z_0=z_0,
                goal_patches=goal_patches,
                proprio_0=proprio_0,
                goal_proprio=goal_proprio,
                cls_0=cls_0,
                goal_cls=goal_cls,
            )
        else:
            eval_fn = cost_fn

        horizon = self.cfg.horizon
        act_dim = self.cfg.action_dim
        if self._warm_mean is not None and self._warm_mean.shape == (horizon, act_dim):
            mean = self._warm_mean.to(target_device).clone()
        else:
            mean = torch.zeros((horizon, act_dim), device=target_device, dtype=torch.float32)

        std = torch.full(
            (horizon, act_dim),
            self.cfg.init_std,
            device=target_device,
            dtype=torch.float32,
        )

        best_cost = float("inf")
        best_seq = mean.clone()
        best_history: list[float] = []
        mean_history: list[float] = []

        for _ in range(self.cfg.num_iters):
            noise = torch.randn(
                (self.cfg.num_samples, horizon, act_dim),
                generator=self._generator,
                dtype=torch.float32,
            ).to(target_device)
            samples = mean.unsqueeze(0) + std.unsqueeze(0) * noise
            samples = torch.clamp(samples, self.cfg.action_low, self.cfg.action_high)

            # Evaluate current incumbent alongside samples to guarantee monotonic best-so-far
            candidates = torch.cat([best_seq.unsqueeze(0), samples], dim=0)
            costs = eval_fn(candidates)

            iter_best_idx = int(torch.argmin(costs).item())
            iter_best_cost = float(costs[iter_best_idx].item())
            if iter_best_cost <= best_cost:
                best_cost = iter_best_cost
                best_seq = candidates[iter_best_idx].clone()

            sample_costs = costs[1:]
            elite_idx = torch.topk(
                sample_costs, k=self.cfg.num_elites, largest=False
            ).indices
            elites = samples[elite_idx]  # [E, H, D_a]

            elite_mean = elites.mean(dim=0)
            elite_std = elites.std(dim=0, unbiased=False).clamp_min(self.cfg.min_std)
            mom = self.cfg.momentum
            mean = (1.0 - mom) * elite_mean + mom * mean
            std = (1.0 - mom) * elite_std + mom * std

            best_history.append(best_cost)
            mean_history.append(float(sample_costs.mean().item()))

        self._warm_mean = best_seq.detach().clone()
        latency_ms = (time.perf_counter() - t_start) * 1000.0
        return PlanResult(
            action_seq=best_seq,
            best_cost=best_cost,
            best_cost_history=best_history,
            mean_cost_history=mean_history,
            latency_ms=latency_ms,
            num_tokens=meta["num_tokens"],
        )
