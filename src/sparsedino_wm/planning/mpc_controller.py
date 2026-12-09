"""Closed-loop receding-horizon MPC controller orchestrating encoder, planner, and env."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from omegaconf import DictConfig

from sparsedino_wm.data.normalization import EnvNormalizer
from sparsedino_wm.models.dynamics_vit import CausalDynamicsViT
from sparsedino_wm.models.encoder import BaseVisionEncoder
from sparsedino_wm.models.rollout import LatentRolloutEngine
from sparsedino_wm.planning.cem import CEMConfig, CEMPlanner
from sparsedino_wm.planning.costs import LatentCostConfig
from sparsedino_wm.planning.mppi import MPPIConfig, MPPIPlanner


@dataclass
class EpisodeRolloutTrace:
    """Telemetry recorded across one closed-loop MPC evaluation episode."""

    episode_id: str
    success: bool
    final_goal_distance: float
    initial_goal_distance: float
    min_goal_distance: float
    steps_executed: int
    mean_plan_latency_ms: float
    p95_plan_latency_ms: float
    tokens_used: int
    pruning_mode: str
    goal_distances: list[float] = field(default_factory=list)
    planned_costs: list[float] = field(default_factory=list)
    contact_slip_events: int = 0
    proprio_errors: list[float] = field(default_factory=list)
    imagined_vs_actual_cos: list[float] = field(default_factory=list)
    frames: list[torch.Tensor] = field(default_factory=list)


def build_planner_from_cfg(
    cfg: DictConfig | dict[str, Any],
    dynamics: CausalDynamicsViT,
    seed: int = 42,
) -> CEMPlanner | MPPIPlanner:
    """Build CEM or MPPI planner from Hydra configuration."""
    pcfg = cfg.get("planner", cfg) if isinstance(cfg, dict) else getattr(cfg, "planner", cfg)
    dcfg = cfg.get("dynamics", {}) if isinstance(cfg, dict) else getattr(cfg, "dynamics", {})

    def _get(obj: Any, key: str, default: Any) -> Any:
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    planner_type = str(_get(pcfg, "planner_type", "cem")).lower()
    horizon = int(_get(pcfg, "horizon", 8))
    action_dim = int(_get(dcfg, "action_dim", 2))
    pruning_mode = str(_get(pcfg, "pruning_mode", "spatial_prune"))
    pruning_ratio = float(_get(pcfg, "pruning_ratio", 0.40))
    pruning_strategy = str(_get(pcfg, "pruning_strategy", "hybrid"))

    cost_cfg = LatentCostConfig(
        cost_type=str(_get(pcfg, "cost_type", "l2_cosine")),
        terminal_only=True,
        cosine_weight=float(_get(pcfg, "cosine_weight", 0.25)),
        proprio_weight=float(_get(pcfg, "proprio_weight", 0.1)),
    )
    engine = LatentRolloutEngine(dynamics)

    if planner_type == "cem":
        cem_cfg = CEMConfig(
            horizon=horizon,
            action_dim=action_dim,
            num_samples=int(_get(pcfg, "cem_samples", 64)),
            num_elites=int(_get(pcfg, "cem_elites", 8)),
            num_iters=int(_get(pcfg, "cem_iters", 4)),
            momentum=float(_get(pcfg, "momentum", 0.1)),
            init_std=float(_get(pcfg, "init_std", 0.5)),
            min_std=float(_get(pcfg, "min_std", 0.05)),
            action_low=float(_get(pcfg, "action_low", -1.0)),
            action_high=float(_get(pcfg, "action_high", 1.0)),
            pruning_mode=pruning_mode,
            pruning_ratio=pruning_ratio,
            pruning_strategy=pruning_strategy,
        )
        return CEMPlanner(cem_cfg, rollout_engine=engine, cost_cfg=cost_cfg, seed=seed)

    if planner_type == "mppi":
        mppi_cfg = MPPIConfig(
            horizon=horizon,
            action_dim=action_dim,
            num_samples=int(_get(pcfg, "mppi_samples", _get(pcfg, "cem_samples", 64))),
            num_iters=int(_get(pcfg, "mppi_iters", 3)),
            temperature=float(_get(pcfg, "temperature", 0.5)),
            noise_std=float(_get(pcfg, "noise_std", 0.4)),
            action_low=float(_get(pcfg, "action_low", -1.0)),
            action_high=float(_get(pcfg, "action_high", 1.0)),
            pruning_mode=pruning_mode,
            pruning_ratio=pruning_ratio,
            pruning_strategy=pruning_strategy,
        )
        return MPPIPlanner(mppi_cfg, rollout_engine=engine, cost_cfg=cost_cfg, seed=seed)

    raise ValueError(f"Unsupported planner_type: {planner_type}")


class MPCController:
    """Closed-loop receding-horizon MPC controller over frozen DINOv2 + DynamicsViT."""

    def __init__(
        self,
        encoder: BaseVisionEncoder,
        dynamics: CausalDynamicsViT,
        planner: CEMPlanner | MPPIPlanner,
        normalizer: EnvNormalizer | None = None,
        action_repeat: int = 1,
        warm_start: bool = True,
        device: torch.device | str = "cpu",
    ) -> None:
        self.encoder = encoder.to(device).eval()
        self.dynamics = dynamics.to(device).eval()
        self.planner = planner
        self.normalizer = normalizer
        self.action_repeat = max(1, action_repeat)
        self.warm_start = warm_start
        self.device = torch.device(device)

    @torch.no_grad()
    def run_episode(
        self,
        env: Any,
        episode_id: str = "ep_0000",
        max_steps: int = 20,
        seed: int | None = None,
        record_frames: bool = False,
    ) -> EpisodeRolloutTrace:
        """Execute a closed-loop goal-reaching episode in a GoalEnv."""
        self.planner.reset()
        obs = env.reset(seed=seed)

        goal_frame = obs["goal_frame"].to(self.device)
        goal_feat = self.encoder(goal_frame.unsqueeze(0))
        goal_patches = goal_feat.patch_tokens
        goal_cls = goal_feat.cls_tokens
        goal_proprio_raw = obs["goal_proprio"].to(self.device)
        goal_proprio = (
            self.normalizer.normalize_proprio(goal_proprio_raw)
            if self.normalizer is not None
            else goal_proprio_raw
        )

        init_dist = float(obs["goal_distance"])
        distances = [init_dist]
        planned_costs: list[float] = []
        latencies: list[float] = []
        proprio_errs: list[float] = []
        cos_sims: list[float] = []
        frames: list[torch.Tensor] = []
        if record_frames:
            frames.append(obs["frame"].cpu())

        slip_events = 0
        tokens_used = 0
        steps_done = 0
        last_success = bool(obs.get("success", False))

        while steps_done < max_steps and not last_success:
            cur_frame = obs["frame"].to(self.device)
            cur_feat = self.encoder(cur_frame.unsqueeze(0))
            cur_proprio_raw = obs["proprio"].to(self.device)
            cur_proprio = (
                self.normalizer.normalize_proprio(cur_proprio_raw)
                if self.normalizer is not None
                else cur_proprio_raw
            )

            plan = self.planner.plan(
                z_0=cur_feat.patch_tokens,
                goal_patches=goal_patches,
                proprio_0=cur_proprio.unsqueeze(0),
                goal_proprio=goal_proprio.unsqueeze(0),
                cls_0=cur_feat.cls_tokens,
                goal_cls=goal_cls,
            )
            tokens_used = plan.num_tokens
            planned_costs.append(plan.best_cost)
            latencies.append(plan.latency_ms)

            # One-step dynamics prediction check for drift/proprio diagnostics
            act_0_norm = plan.action_seq[:1].unsqueeze(0)  # [1, 1, D_a]
            pred_1 = self.dynamics(
                patch_tokens=cur_feat.patch_tokens.unsqueeze(1),
                actions=act_0_norm,
                proprio=cur_proprio.unsqueeze(0).unsqueeze(1),
            )
            pred_next_z = pred_1.pred_patches[0, 0]  # [N_p, D]
            pred_next_p = pred_1.pred_proprio[0, 0] if pred_1.pred_proprio is not None else None

            raw_actions = (
                self.normalizer.unnormalize_actions(plan.action_seq)
                if self.normalizer is not None
                else plan.action_seq
            )

            exec_k = min(self.action_repeat, max_steps - steps_done)
            for k in range(exec_k):
                step_out = env.step(raw_actions[k].detach().cpu())
                obs = step_out.observation
                steps_done += 1
                last_success = step_out.success
                distances.append(step_out.goal_distance)
                if step_out.info.get("contact_slip", False):
                    slip_events += 1
                if record_frames:
                    frames.append(obs["frame"].cpu())

                if k == 0:
                    next_feat = self.encoder(obs["frame"].to(self.device).unsqueeze(0))
                    cos = torch.nn.functional.cosine_similarity(
                        pred_next_z, next_feat.patch_tokens[0], dim=-1
                    ).mean()
                    cos_sims.append(float(cos.item()))
                    if pred_next_p is not None:
                        next_p_raw = obs["proprio"].to(self.device)
                        next_p = (
                            self.normalizer.normalize_proprio(next_p_raw)
                            if self.normalizer is not None
                            else next_p_raw
                        )
                        proprio_errs.append(float(torch.nn.functional.mse_loss(pred_next_p, next_p).item()))

                if last_success:
                    break

            if self.warm_start:
                self.planner.shift_warm_start(steps=exec_k)
            else:
                self.planner.reset()

        lat_tensor = torch.tensor(latencies if latencies else [0.0], dtype=torch.float32)
        return EpisodeRolloutTrace(
            episode_id=episode_id,
            success=last_success,
            final_goal_distance=distances[-1],
            initial_goal_distance=init_dist,
            min_goal_distance=min(distances),
            steps_executed=steps_done,
            mean_plan_latency_ms=float(lat_tensor.mean().item()),
            p95_plan_latency_ms=float(torch.quantile(lat_tensor, 0.95).item()),
            tokens_used=tokens_used,
            pruning_mode=self.planner.cfg.pruning_mode,
            goal_distances=distances,
            planned_costs=planned_costs,
            contact_slip_events=slip_events,
            proprio_errors=proprio_errs,
            imagined_vs_actual_cos=cos_sims,
            frames=frames,
        )
