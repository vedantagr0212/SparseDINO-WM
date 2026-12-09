"""Resumable ablation sweep runner with --dry-run Hydra config matrix validation."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from sparsedino_wm.utils.config import default_config_dir, load_config, patch_hydra_argparse

patch_hydra_argparse()


@dataclass
class AblationSpec:
    """Single ablation run specification."""

    run_id: str
    overrides: list[str]


def build_ablation_specs(matrix_path: Path | None = None, local_cpu: bool = False) -> list[AblationSpec]:
    """Build deterministic ablation run specs from configs/ablation/matrix.yaml."""
    cfg_dir = default_config_dir()
    mpath = matrix_path if matrix_path is not None else (cfg_dir / "ablation" / "matrix.yaml")
    matrix = OmegaConf.load(mpath)

    specs: list[AblationSpec] = []
    enc_override = "encoder=mock_dino" if local_cpu else "encoder=dinov2_vits14"

    # 1. Core benchmark x pruning regime x seed matrix
    for bench in matrix.benchmarks:
        env_name = str(bench.env)
        data_ovr = "data=synthetic" if local_cpu else str(bench.data_override)
        eval_ovr = "eval.env_name=mock_2d" if local_cpu else str(bench.eval_override)
        for regime in matrix.pruning_regimes:
            tag = str(regime.tag)
            for seed in matrix.seeds:
                run_id = f"{env_name}_{tag}_h8_propTrue_cem_s{seed}"
                overrides = [
                    enc_override,
                    data_ovr,
                    eval_ovr,
                    "planner=cem",
                    "planner.horizon=8",
                    "dynamics.use_proprio=true",
                    f"seed={seed}",
                    f"run_id={run_id}",
                    *[str(o) for o in regime.overrides],
                ]
                specs.append(AblationSpec(run_id=run_id, overrides=overrides))

    # 2. Horizon sweep (H in {4, 8, 12, 16})
    for h in matrix.horizons:
        run_id = f"pusht_prune_40_h{h}_propTrue_cem_s42"
        specs.append(
            AblationSpec(
                run_id=run_id,
                overrides=[
                    enc_override,
                    "data=synthetic" if local_cpu else "data=pusht_pointmaze",
                    "eval.env_name=mock_2d" if local_cpu else "eval.env_name=pusht",
                    "planner=cem",
                    "planner.pruning_mode=spatial_prune",
                    "planner.pruning_ratio=0.40",
                    f"planner.horizon={int(h)}",
                    "seed=42",
                    f"run_id={run_id}",
                ],
            )
        )

    # 3. Proprioception on/off & CEM vs MPPI
    for use_prop in matrix.use_proprio_flags:
        for planner_name in matrix.planners:
            run_id = f"pusht_prune_40_h8_prop{use_prop}_{planner_name}_s42"
            specs.append(
                AblationSpec(
                    run_id=run_id,
                    overrides=[
                        enc_override,
                        "data=synthetic" if local_cpu else "data=pusht_pointmaze",
                        "eval.env_name=mock_2d" if local_cpu else "eval.env_name=pusht",
                        f"planner={planner_name}",
                        "planner.pruning_mode=spatial_prune",
                        "planner.pruning_ratio=0.40",
                        "planner.horizon=8",
                        f"dynamics.use_proprio={str(bool(use_prop)).lower()}",
                        "seed=42",
                        f"run_id={run_id}",
                    ],
                )
            )

    # 4. Also validate every standalone ablation preset YAML under configs/ablation/
    ablation_dir = cfg_dir / "ablation"
    for preset in sorted(ablation_dir.glob("*.yaml")):
        if preset.stem == "matrix":
            continue
        run_id = f"preset_{preset.stem}"
        specs.append(
            AblationSpec(
                run_id=run_id,
                overrides=[
                    f"+ablation={preset.stem}",
                    f"run_id={run_id}",
                ],
            )
        )

    return specs


def validate_ablation_spec(spec: AblationSpec, output_dir: str = "runs") -> DictConfig:
    """Compose Hydra config for spec and assert zero missing keys or unresolved interpolations."""
    cfg = load_config(overrides=[*spec.overrides, f'output_dir="{output_dir}"'])
    missing = OmegaConf.missing_keys(cfg)
    if missing:
        raise ValueError(f"Ablation {spec.run_id} has missing Hydra keys: {sorted(missing)}")
    # Force full interpolation resolution
    resolved = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    if not isinstance(resolved, dict):
        raise ValueError(f"Resolved config for {spec.run_id} is not a dict.")
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="SparseDINO-WM resumable ablation runner")
    parser.add_argument("--dry-run", action="store_true", help="Validate all Hydra ablation configs only")
    parser.add_argument("--output-dir", type=str, default="runs", help="Output runs directory")
    parser.add_argument("--local-cpu", action="store_true", help="Use mock_dino + mock_2d overrides")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of runs")
    args = parser.parse_args()

    specs = build_ablation_specs(local_cpu=args.local_cpu)
    if args.limit is not None:
        specs = specs[: args.limit]

    validated: list[dict[str, Any]] = []
    for spec in specs:
        cfg = validate_ablation_spec(spec, output_dir=args.output_dir)
        validated.append(
            {
                "run_id": spec.run_id,
                "encoder": str(cfg.encoder.name),
                "env": str(cfg.eval.env_name),
                "planner": str(cfg.planner.planner_type),
                "pruning_mode": str(cfg.planner.pruning_mode),
                "pruning_ratio": float(cfg.planner.pruning_ratio),
                "horizon": int(cfg.planner.horizon),
                "use_proprio": bool(cfg.dynamics.use_proprio),
                "seed": int(cfg.seed),
            }
        )

    if args.dry_run:
        out_path = Path(args.output_dir) / "ablation_dry_run.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(validated, indent=2), encoding="utf-8")
        print(f"DRY_RUN_OK validated={len(validated)} manifest={out_path}")
        return

    from scripts.evaluate_mpc import evaluate_mpc
    from scripts.train_wm import run_training

    for spec in specs:
        run_dir = Path(args.output_dir) / spec.run_id
        summary_file = run_dir / "eval_summary.json"
        if summary_file.exists():
            print(f"SKIP_COMPLETED run_id={spec.run_id}")
            continue
        cfg = validate_ablation_spec(spec, output_dir=args.output_dir)
        ckpt_path = run_training(cfg)
        evaluate_mpc(cfg, checkpoint_path=ckpt_path)


if __name__ == "__main__":
    main()
