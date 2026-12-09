"""Evaluate closed-loop receding-horizon MPC (CEM/MPPI) on PushT, PointMaze, or Mock2D."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from sparsedino_wm.data.normalization import EnvNormalizer
from sparsedino_wm.engine.trainer import build_dynamics_from_cfg
from sparsedino_wm.eval.envs import build_env
from sparsedino_wm.models.encoder import build_encoder
from sparsedino_wm.planning.mpc_controller import MPCController, build_planner_from_cfg
from sparsedino_wm.utils.config import default_config_dir, patch_hydra_argparse
from sparsedino_wm.utils.seeding import resolve_device, seed_everything
from sparsedino_wm.utils.tracking import ExperimentTracker

patch_hydra_argparse()


def evaluate_mpc(cfg: DictConfig, checkpoint_path: str | Path | None = None) -> dict[str, Any]:
    """Run closed-loop MPC evaluation and write eval_summary.json."""
    seed = int(cfg.seed)
    seed_everything(seed, deterministic=bool(cfg.deterministic))
    device = resolve_device(str(cfg.device))

    encoder = build_encoder(cfg, seed=seed).to(device)
    dynamics = build_dynamics_from_cfg(cfg).to(device)
    normalizer: EnvNormalizer | None = None

    ckpt_arg = checkpoint_path or OmegaConf.select(cfg, "training.resume_from", default=None)
    if ckpt_arg is not None and Path(str(ckpt_arg)).exists():
        ckpt: dict[str, Any] = torch.load(str(ckpt_arg), map_location=device, weights_only=False)
        dynamics.load_state_dict(ckpt["model_state_dict"])
        if ckpt.get("normalizer") is not None:
            normalizer = EnvNormalizer.from_dict(ckpt["normalizer"])

    planner = build_planner_from_cfg(cfg, dynamics=dynamics, seed=seed)
    controller = MPCController(
        encoder=encoder,
        dynamics=dynamics,
        planner=planner,
        normalizer=normalizer,
        action_repeat=int(cfg.planner.action_repeat),
        warm_start=bool(cfg.planner.warm_start),
        device=device,
    )

    env = build_env(
        env_name=str(cfg.eval.env_name),
        image_size=int(cfg.encoder.image_size),
        success_threshold=float(cfg.eval.success_threshold),
        max_steps=int(cfg.eval.max_steps),
        seed=seed,
    )

    num_eps = int(cfg.eval.num_episodes)
    traces = []
    with ExperimentTracker(cfg) as tracker:
        for i in range(num_eps):
            trace = controller.run_episode(
                env=env,
                episode_id=f"{cfg.eval.env_name}_eval_{i:04d}",
                max_steps=int(cfg.eval.max_steps),
                seed=seed + i,
                record_frames=bool(cfg.eval.record_video),
            )
            traces.append(trace)
            tracker.log_metrics(
                {
                    "success": float(trace.success),
                    "final_goal_distance": trace.final_goal_distance,
                    "mean_plan_latency_ms": trace.mean_plan_latency_ms,
                    "tokens_used": trace.tokens_used,
                },
                step=i,
                split="eval",
            )

        summary: dict[str, Any] = {
            "env_name": str(cfg.eval.env_name),
            "planner_type": str(cfg.planner.planner_type),
            "pruning_mode": str(cfg.planner.pruning_mode),
            "pruning_ratio": float(cfg.planner.pruning_ratio),
            "num_episodes": num_eps,
            "success_rate": sum(1 for t in traces if t.success) / max(1, num_eps),
            "mean_final_goal_distance": sum(t.final_goal_distance for t in traces) / max(1, num_eps),
            "mean_min_goal_distance": sum(t.min_goal_distance for t in traces) / max(1, num_eps),
            "mean_plan_latency_ms": sum(t.mean_plan_latency_ms for t in traces) / max(1, num_eps),
            "tokens_used": traces[0].tokens_used if traces else 0,
            "episodes": [
                {
                    "episode_id": t.episode_id,
                    "success": t.success,
                    "initial_goal_distance": t.initial_goal_distance,
                    "final_goal_distance": t.final_goal_distance,
                    "steps_executed": t.steps_executed,
                    "mean_plan_latency_ms": t.mean_plan_latency_ms,
                }
                for t in traces
            ],
        }
        summary_path = tracker.save_json("eval_summary.json", summary)
        print(f"EVAL_COMPLETE summary={summary_path}")
        return summary


@hydra.main(version_base=None, config_path=str(default_config_dir()), config_name="config")
def main(cfg: DictConfig) -> None:
    evaluate_mpc(cfg)


if __name__ == "__main__":
    main()
