"""Phase 5 Verification Gate: CEM/MPPI convergence, closed-loop MPC, pruning mode toggles."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from sparsedino_wm.eval.envs import Mock2DKinematicEnv
from sparsedino_wm.models.dynamics_vit import CausalDynamicsViT
from sparsedino_wm.models.encoder import MockDINOv2Encoder
from sparsedino_wm.models.rollout import LatentRolloutEngine
from sparsedino_wm.planning.cem import CEMConfig, CEMPlanner
from sparsedino_wm.planning.costs import LatentCostConfig
from sparsedino_wm.planning.mpc_controller import MPCController
from sparsedino_wm.planning.mppi import MPPIConfig, MPPIPlanner
from sparsedino_wm.utils.seeding import seed_everything

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _synthetic_quadratic_cost(action_seqs: torch.Tensor) -> torch.Tensor:
    """Analytic control objective: J(a) = || sum_t 0.2 * a_t - target ||^2 + 0.05 ||a||^2."""
    target = torch.tensor([0.7, -0.5], device=action_seqs.device, dtype=action_seqs.dtype)
    end_pos = 0.2 * action_seqs.sum(dim=1)  # [N, 2]
    goal_cost = ((end_pos - target.unsqueeze(0)) ** 2).sum(dim=-1)
    effort_cost = 0.05 * (action_seqs**2).mean(dim=(1, 2))
    return goal_cost + effort_cost


def test_cem_and_mppi_monotonic_cost_reduction() -> None:
    """Both CEM and MPPI reduce planned goal cost monotonically across iterations."""
    seed_everything(42)
    cem = CEMPlanner(
        CEMConfig(horizon=8, action_dim=2, num_samples=64, num_elites=8, num_iters=6),
        seed=42,
    )
    cem_res = cem.plan(cost_fn=_synthetic_quadratic_cost)
    assert len(cem_res.best_cost_history) == 6
    assert cem_res.best_cost_history[-1] < cem_res.best_cost_history[0]
    assert cem_res.best_cost_history[-1] < 0.05
    for i in range(1, len(cem_res.best_cost_history)):
        assert cem_res.best_cost_history[i] <= cem_res.best_cost_history[i - 1] + 1e-8

    mppi = MPPIPlanner(
        MPPIConfig(horizon=8, action_dim=2, num_samples=64, num_iters=6, temperature=0.25),
        seed=42,
    )
    mppi_res = mppi.plan(cost_fn=_synthetic_quadratic_cost)
    assert len(mppi_res.best_cost_history) == 6
    assert mppi_res.best_cost_history[-1] < mppi_res.best_cost_history[0]
    assert mppi_res.best_cost_history[-1] < 0.1
    for i in range(1, len(mppi_res.best_cost_history)):
        assert mppi_res.best_cost_history[i] <= mppi_res.best_cost_history[i - 1] + 1e-8


@pytest.mark.parametrize("pruning_mode,expected_tokens", [("dense", 256), ("spatial_prune", 154), ("cls_only", 1)])
def test_cem_loop_runs_with_all_pruning_modes(pruning_mode: str, expected_tokens: int) -> None:
    """Verify dense, spatial_prune(40%), and cls_only run cleanly through the identical CEM loop."""
    seed_everything(42)
    encoder = MockDINOv2Encoder(embed_dim=192, patch_size=14, image_size=224, seed=42)
    dynamics = CausalDynamicsViT(
        embed_dim=192,
        depth=2,
        num_heads=4,
        max_history=8,
        action_dim=2,
        proprio_dim=4,
        num_patches=256,
    )
    engine = LatentRolloutEngine(dynamics)
    planner = CEMPlanner(
        CEMConfig(
            horizon=4,
            action_dim=2,
            num_samples=12,
            num_elites=4,
            num_iters=2,
            pruning_mode=pruning_mode,
            pruning_ratio=0.40,
        ),
        rollout_engine=engine,
        cost_cfg=LatentCostConfig(),
        seed=42,
    )
    controller = MPCController(encoder=encoder, dynamics=dynamics, planner=planner)
    env = Mock2DKinematicEnv(max_steps=3, seed=42)
    trace = controller.run_episode(env, episode_id=f"toggle_{pruning_mode}", max_steps=3, seed=42)
    assert trace.tokens_used == expected_tokens
    assert trace.pruning_mode == pruning_mode
    assert trace.steps_executed >= 1


def test_closed_loop_eval_script_against_smoke_checkpoint(tmp_path: Path) -> None:
    """Train a tiny smoke checkpoint and evaluate closed-loop MPC, exporting eval_summary.json."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")

    train_cmd = [
        sys.executable,
        "scripts/train_wm.py",
        "encoder=mock_dino",
        "training.epochs=1",
        "training.batch_size=4",
        "data.num_episodes=4",
        "data.episode_length=8",
        "data.seq_len=4",
        "dynamics.depth=2",
        f'output_dir="{tmp_path.as_posix()}"',
        "run_id=train_p5",
        f'hydra.run.dir="{(tmp_path / "hydra_train").as_posix()}"',
    ]
    subprocess.run(train_cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, check=True)
    ckpt_path = tmp_path / "train_p5" / "checkpoints" / "last.pt"
    assert ckpt_path.exists()

    eval_cmd = [
        sys.executable,
        "scripts/evaluate_mpc.py",
        "encoder=mock_dino",
        "dynamics.depth=2",
        "planner=cem",
        "planner.horizon=4",
        "planner.cem_samples=12",
        "planner.cem_elites=4",
        "planner.cem_iters=2",
        "eval.num_episodes=2",
        "eval.max_steps=4",
        f'training.resume_from="{ckpt_path.as_posix()}"',
        f'output_dir="{tmp_path.as_posix()}"',
        "run_id=eval_p5",
        f'hydra.run.dir="{(tmp_path / "hydra_eval").as_posix()}"',
    ]
    proc = subprocess.run(eval_cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, check=True)
    assert "EVAL_COMPLETE" in proc.stdout

    summary_path = tmp_path / "eval_p5" / "eval_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["pruning_mode"] == "spatial_prune"
    assert summary["tokens_used"] == 154
    assert 0.0 <= summary["success_rate"] <= 1.0
    assert summary["mean_final_goal_distance"] >= 0.0
