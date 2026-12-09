"""Phase 6 Verification Gate: ablation dry-run, drift/failure/latency diagnostics, report generator."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from sparsedino_wm.data.feature_cache import generate_synthetic_episodes
from sparsedino_wm.eval.drift_analysis import analyze_rollout_drift
from sparsedino_wm.eval.envs import Mock2DKinematicEnv
from sparsedino_wm.eval.failure_taxonomy import build_failure_taxonomy
from sparsedino_wm.eval.profiler import profile_planner_latency
from sparsedino_wm.models.dynamics_vit import CausalDynamicsViT
from sparsedino_wm.models.encoder import MockDINOv2Encoder
from sparsedino_wm.models.rollout import LatentRolloutEngine
from sparsedino_wm.planning.cem import CEMConfig, CEMPlanner
from sparsedino_wm.planning.mpc_controller import EpisodeRolloutTrace, MPCController
from sparsedino_wm.utils.seeding import seed_everything

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_ablation_dry_run_validates_all_hydra_configs(tmp_path: Path) -> None:
    """python scripts/run_ablations.py --dry-run validates every Hydra preset with zero missing keys."""
    cmd = [
        sys.executable,
        "scripts/run_ablations.py",
        "--dry-run",
        "--output-dir",
        str(tmp_path),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, check=True)
    assert "DRY_RUN_OK" in proc.stdout

    manifest_path = tmp_path / "ablation_dry_run.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest) >= 35


def test_drift_failure_and_latency_diagnostics_end_to_end(tmp_path: Path) -> None:
    """Drift sweep (H=1..16), failure taxonomy, and latency profiler write valid JSON artifacts."""
    seed_everything(42)
    encoder = MockDINOv2Encoder(embed_dim=128, patch_size=14, image_size=224, seed=42)
    dynamics = CausalDynamicsViT(
        embed_dim=128,
        depth=2,
        num_heads=4,
        max_history=8,
        action_dim=2,
        proprio_dim=4,
        num_patches=256,
    )

    episodes = generate_synthetic_episodes(
        num_episodes=2,
        episode_length=17,
        image_size=224,
        seed=42,
        encoder=encoder,
        include_frames=False,
    )
    z_seq = torch.stack([ep.patch_tokens for ep in episodes if ep.patch_tokens is not None], dim=0)
    a_seq = torch.stack([ep.actions for ep in episodes], dim=0)
    p_seq = torch.stack([ep.proprio for ep in episodes], dim=0)

    drift = analyze_rollout_drift(
        model=dynamics,
        patch_tokens=z_seq,
        actions=a_seq,
        proprio=p_seq,
        max_horizon=16,
        alert_horizon=12,
        cosine_decay_threshold=0.75,
        pruning_mode="spatial_prune",
        pruning_ratio=0.40,
    )
    drift_path = drift.save_json(tmp_path / "drift_curve.json")
    assert drift_path.exists()
    drift_data = json.loads(drift_path.read_text(encoding="utf-8"))
    assert drift_data["max_horizon"] == 16
    assert len(drift_data["points"]) == 16
    assert any(pt["beyond_alert_horizon"] for pt in drift_data["points"])

    # Closed-loop trace + synthetic failed traces for failure taxonomy & video export
    controller = MPCController(
        encoder=encoder,
        dynamics=dynamics,
        planner=CEMPlanner(
            CEMConfig(horizon=4, num_samples=8, num_elites=4, num_iters=2),
            rollout_engine=LatentRolloutEngine(dynamics),
            seed=42,
        ),
    )
    env = Mock2DKinematicEnv(max_steps=3, seed=42)
    live_trace = controller.run_episode(
        env, episode_id="smoke_ep_0", max_steps=3, seed=42, record_frames=True
    )
    slip_trace = EpisodeRolloutTrace(
        episode_id="slip_ep_1",
        success=False,
        final_goal_distance=0.35,
        initial_goal_distance=0.38,
        min_goal_distance=0.32,
        steps_executed=3,
        mean_plan_latency_ms=10.0,
        p95_plan_latency_ms=12.0,
        tokens_used=154,
        pruning_mode="spatial_prune",
        goal_distances=[0.38, 0.36, 0.35],
        contact_slip_events=3,
        proprio_errors=[0.05, 0.06],
        imagined_vs_actual_cos=[0.90, 0.88],
        frames=live_trace.frames,
    )

    tax_path = tmp_path / "failure_taxonomy.json"
    taxonomy = build_failure_taxonomy(
        [live_trace, slip_trace],
        output_path=tax_path,
        video_dir=tmp_path / "videos",
    )
    assert tax_path.exists()
    assert taxonomy["category_counts"]["contact_slip"] >= 1

    latency_path = tmp_path / "latency_profile.json"
    latency = profile_planner_latency(
        model=dynamics,
        planner_type="cem",
        horizon=4,
        num_samples=8,
        num_elites=4,
        num_iters=2,
        warmup_runs=1,
        profile_runs=2,
        output_path=latency_path,
    )
    assert latency_path.exists()
    assert len(latency["entries"]) == 5


def test_generate_report_renders_markdown_and_csv(tmp_path: Path) -> None:
    """python scripts/generate_report.py renders valid Markdown tables and CSV summaries."""
    run_dir = tmp_path / "runs" / "smoke_run_01"
    run_dir.mkdir(parents=True)
    (run_dir / "eval_summary.json").write_text(
        json.dumps(
            {
                "env_name": "mock_2d",
                "planner_type": "cem",
                "pruning_mode": "spatial_prune",
                "pruning_ratio": 0.4,
                "tokens_used": 154,
                "success_rate": 0.7,
                "mean_final_goal_distance": 0.12,
                "mean_plan_latency_ms": 18.5,
            }
        ),
        encoding="utf-8",
    )

    out_md = tmp_path / "report.md"
    out_csv = tmp_path / "summary.csv"
    cmd = [
        sys.executable,
        "scripts/generate_report.py",
        "--runs-dir",
        str(tmp_path / "runs"),
        "--out-md",
        str(out_md),
        "--out-csv",
        str(out_csv),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, check=True)
    assert "REPORT_READY" in proc.stdout

    md_text = out_md.read_text(encoding="utf-8")
    csv_text = out_csv.read_text(encoding="utf-8")
    assert "SparseDINO-WM (40% Spatial Prune)" in md_text
    assert "75.0%" in md_text and "96.7%" in md_text and "43.3%" in md_text
    assert "smoke_run_01" in md_text
    assert "smoke_run_01" in csv_text
