"""Model Predictive Path Integral (MPPI) planner with softmax trajectory weighting."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from sparsedino_wm.models.rollout import LatentRolloutEngine
from sparsedino_wm.planning.cem import PlanResult, RolloutCostFn
from sparsedino_wm.planning.costs import LatentCostConfig, compute_latent_cost


@dataclass
class MPPIConfig:
    """Configuration for batched MPPI trajectory optimization."""

    horizon: int = 8
    action_dim: int = 2
    num_samples: int = 64
    num_iters: int = 3
    temperature: float = 0.5
    noise_std: float = 0.4
    action_low: float = -1.0
    action_high: float = 1.0
    pruning_mode: str = "spatial_prune"
    pruning_ratio: float = 0.40
    pruning_strategy: str = "hybrid"


class MPPIPlanner:
    """Temperature-scaled softmax trajectory optimizer over pruned world-model rollouts."""

    def __init__(
        self,
        cfg: MPPIConfig,
        rollout_engine: LatentRolloutEngine | None = None,
        cost_cfg: LatentCostConfig | None = None,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg
        self.rollout_engine = rollout_engine
        self.cost_cfg = cost_cfg if cost_cfg is not None else LatentCostConfig()
        self._generator = torch.Generator().manual_seed(seed)
        self._warm_mean: torch.Tensor | None = None

    def reset(self) -> None:
        self._warm_mean = None

    def shift_warm_start(self, steps: int = 1) -> None:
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
            raise RuntimeError("MPPIPlanner requires either rollout_engine or explicit cost_fn.")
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
        """Optimize trajectory via MPPI importance-weighted path integration."""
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
            nominal = self._warm_mean.to(target_device).clone()
        else:
            nominal = torch.zeros((horizon, act_dim), device=target_device, dtype=torch.float32)

        best_cost = float("inf")
        best_seq = nominal.clone()
        best_history: list[float] = []
        mean_history: list[float] = []

        temp = max(1e-4, self.cfg.temperature)

        for _ in range(self.cfg.num_iters):
            noise = torch.randn(
                (self.cfg.num_samples, horizon, act_dim),
                generator=self._generator,
                dtype=torch.float32,
            ).to(target_device) * self.cfg.noise_std

            samples = torch.clamp(nominal.unsqueeze(0) + noise, self.cfg.action_low, self.cfg.action_high)
            costs = eval_fn(samples)

            min_cost = costs.min()
            weights = torch.softmax(-(costs - min_cost) / temp, dim=0)  # [N]
            nominal = torch.clamp(
                torch.sum(weights.view(-1, 1, 1) * samples, dim=0),
                self.cfg.action_low,
                self.cfg.action_high,
            )

            # Evaluate updated nominal trajectory too
            nom_cost = float(eval_fn(nominal.unsqueeze(0)).item())
            sample_best_idx = int(torch.argmin(costs).item())
            sample_best_cost = float(costs[sample_best_idx].item())

            if nom_cost <= best_cost and nom_cost <= sample_best_cost:
                best_cost = nom_cost
                best_seq = nominal.clone()
            elif sample_best_cost <= best_cost:
                best_cost = sample_best_cost
                best_seq = samples[sample_best_idx].clone()

            best_history.append(best_cost)
            mean_history.append(float(costs.mean().item()))

        self._warm_mean = nominal.detach().clone()
        latency_ms = (time.perf_counter() - t_start) * 1000.0
        return PlanResult(
            action_seq=best_seq,
            best_cost=best_cost,
            best_cost_history=best_history,
            mean_cost_history=mean_history,
            latency_ms=latency_ms,
            num_tokens=meta["num_tokens"],
        )
