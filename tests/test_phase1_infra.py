"""Phase 1 Verification Gate: deterministic seeding, Hydra config overrides, and tracking."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from sparsedino_wm.utils.seeding import make_generator, seed_everything
from sparsedino_wm.utils.tracking import ExperimentTracker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"


def test_deterministic_seeding_bitwise_identical() -> None:
    """Two consecutive seeded runs (seed=42) must produce bitwise-identical random outputs."""
    seed_everything(42, deterministic=True)
    t1 = torch.randn(8, 16)
    n1 = np.random.randn(8, 16)
    g1 = make_generator(42)
    tg1 = torch.rand(4, 4, generator=g1)

    seed_everything(42, deterministic=True)
    t2 = torch.randn(8, 16)
    n2 = np.random.randn(8, 16)
    g2 = make_generator(42)
    tg2 = torch.rand(4, 4, generator=g2)

    assert torch.equal(t1, t2)
    assert np.array_equal(n1, n2)
    assert torch.equal(tg1, tg2)


def test_hydra_compose_overrides_and_tracker_dump(tmp_path: Path) -> None:
    """Hydra overrides resolve properly and dump to runs/<run_id>/config_resolved.yaml."""
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="config",
            overrides=[
                "dynamics.depth=6",
                "planner.cem_samples=256",
                f"output_dir={tmp_path.as_posix()}",
                "run_id=test_phase1_run",
            ],
        )

    assert cfg.dynamics.depth == 6
    assert cfg.planner.cem_samples == 256

    with ExperimentTracker(cfg) as tracker:
        tracker.log_metrics({"loss": 0.125, "step_ms": 4.2}, step=1, split="train")

    resolved_path = tmp_path / "test_phase1_run" / "config_resolved.yaml"
    metrics_path = tmp_path / "test_phase1_run" / "metrics.jsonl"
    metadata_path = tmp_path / "test_phase1_run" / "metadata.json"

    assert resolved_path.exists()
    assert metrics_path.exists()
    assert metadata_path.exists()

    loaded = OmegaConf.load(resolved_path)
    assert loaded.dynamics.depth == 6
    assert loaded.planner.cem_samples == 256

    lines = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    assert lines[0]["loss"] == 0.125
    assert lines[0]["step"] == 1
    assert "git_sha" in lines[0]


def test_hydra_cli_override_subprocess(tmp_path: Path) -> None:
    """CLI entrypoint resolves overrides and dumps config_resolved.yaml under output_dir."""
    out_posix = tmp_path.as_posix()
    hydra_dir = (tmp_path / "hydra_tmp").as_posix()
    cmd = [
        sys.executable,
        "-m",
        "sparsedino_wm.cli",
        "dynamics.depth=6",
        "planner.cem_samples=256",
        f'output_dir="{out_posix}"',
        "run_id=cli_override_run",
        f'hydra.run.dir="{hydra_dir}"',
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, check=True)
    assert "CONFIG_RESOLVED=" in proc.stdout

    resolved_yaml = tmp_path / "cli_override_run" / "config_resolved.yaml"
    assert resolved_yaml.exists()
    loaded = OmegaConf.load(resolved_yaml)
    assert loaded.dynamics.depth == 6
    assert loaded.planner.cem_samples == 256
