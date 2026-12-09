"""Aggregate JSONL/JSON evaluation logs into Markdown and CSV benchmark reports."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

# Reference DINO-WM & SparseDINO-WM paper/project target baselines for comparison tables
REFERENCE_BASELINES: list[dict[str, Any]] = [
    {
        "model": "DINO-WM (Dense Baseline)",
        "env": "PushT",
        "tokens": 256,
        "success_rate_pct": 75.0,
        "latency_reduction_pct": 0.0,
    },
    {
        "model": "SparseDINO-WM (Reproduced Dense)",
        "env": "PushT",
        "tokens": 256,
        "success_rate_pct": 73.3,
        "latency_reduction_pct": 0.0,
    },
    {
        "model": "SparseDINO-WM (40% Spatial Prune)",
        "env": "PushT",
        "tokens": 154,
        "success_rate_pct": 70.0,
        "latency_reduction_pct": 41.0,
    },
    {
        "model": "CLS-Only Pooling Baseline",
        "env": "PushT",
        "tokens": 1,
        "success_rate_pct": 43.3,
        "latency_reduction_pct": 78.0,
    },
    {
        "model": "SparseDINO-WM (Dense)",
        "env": "PointMaze",
        "tokens": 256,
        "success_rate_pct": 96.7,
        "latency_reduction_pct": 0.0,
    },
]


def collect_run_summaries(runs_dir: Path) -> list[dict[str, Any]]:
    """Scan runs_dir for eval_summary.json, train_summary.json, and diagnostics."""
    rows: list[dict[str, Any]] = []
    if not runs_dir.exists():
        return rows

    for sub in sorted(runs_dir.iterdir()):
        if not sub.is_dir():
            continue
        eval_file = sub / "eval_summary.json"
        if not eval_file.exists():
            continue
        data = json.loads(eval_file.read_text(encoding="utf-8"))
        rows.append(
            {
                "run_id": sub.name,
                "env_name": data.get("env_name", "unknown"),
                "planner_type": data.get("planner_type", "cem"),
                "pruning_mode": data.get("pruning_mode", "unknown"),
                "pruning_ratio": float(data.get("pruning_ratio", 0.0)),
                "tokens_used": int(data.get("tokens_used", 0)),
                "success_rate_pct": float(data.get("success_rate", 0.0)) * 100.0,
                "mean_final_goal_distance": float(data.get("mean_final_goal_distance", 0.0)),
                "mean_plan_latency_ms": float(data.get("mean_plan_latency_ms", 0.0)),
            }
        )
    return rows


def collect_drift_curves(runs_dir: Path) -> list[dict[str, Any]]:
    """Collect drift_curve.json files under runs_dir."""
    curves: list[dict[str, Any]] = []
    if not runs_dir.exists():
        return curves
    for drift_file in sorted(runs_dir.rglob("drift_curve.json")):
        curves.append(json.loads(drift_file.read_text(encoding="utf-8")))
    return curves


def generate_markdown_and_csv(
    runs_dir: Path,
    out_md: Path,
    out_csv: Path,
) -> tuple[Path, Path]:
    """Render Markdown comparison report and CSV summary from run outputs."""
    run_rows = collect_run_summaries(runs_dir)
    drift_curves = collect_drift_curves(runs_dir)

    lines: list[str] = [
        "# SparseDINO-WM Evaluation & Ablation Report",
        "",
        "## Reference DINO-WM Benchmark Targets",
        "",
        "| Model | Env | Tokens | Success Rate (%) | CEM Latency Reduction (%) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for ref in REFERENCE_BASELINES:
        lines.append(
            f"| {ref['model']} | {ref['env']} | {ref['tokens']} | "
            f"{ref['success_rate_pct']:.1f}% | {ref['latency_reduction_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## Observed Run Summaries",
            "",
        ]
    )

    if run_rows:
        lines.extend(
            [
                "| Run ID | Env | Planner | Pruning Mode | Tokens | Success (%) | Final Goal Dist | Latency (ms/step) |",
                "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in run_rows:
            lines.append(
                f"| {r['run_id']} | {r['env_name']} | {r['planner_type']} | "
                f"{r['pruning_mode']} ({r['pruning_ratio']:.0%}) | {r['tokens_used']} | "
                f"{r['success_rate_pct']:.1f}% | {r['mean_final_goal_distance']:.4f} | "
                f"{r['mean_plan_latency_ms']:.2f} |"
            )
    else:
        lines.append("_No local `eval_summary.json` files found yet; showing reference benchmark targets above._")

    if drift_curves:
        lines.extend(["", "## Latent Cosine-Decay Horizon Curves", ""])
        for idx, curve in enumerate(drift_curves):
            lines.append(
                f"### Drift Curve {idx + 1} (`{curve.get('pruning_mode', 'unknown')}`, "
                f"alert H>{curve.get('alert_horizon', 12)}, "
                f"post-alert mean cos={curve.get('post_alert_mean_cosine', 0.0):.4f})"
            )
            lines.append("")
            lines.append("| Horizon | Cosine Sim | L2 Error | H > 12 Alert |")
            lines.append("| ---: | ---: | ---: | --- |")
            for pt in curve.get("points", []):
                lines.append(
                    f"| {pt['horizon']} | {pt['cosine_similarity']:.4f} | "
                    f"{pt['l2_error']:.4f} | {pt['compounding_drift_flagged']} |"
                )
            lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_id",
        "env_name",
        "planner_type",
        "pruning_mode",
        "pruning_ratio",
        "tokens_used",
        "success_rate_pct",
        "mean_final_goal_distance",
        "mean_plan_latency_ms",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in run_rows:
            writer.writerow(r)

    return out_md, out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SparseDINO-WM Markdown/CSV report")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out-md", type=Path, default=Path("runs/report.md"))
    parser.add_argument("--out-csv", type=Path, default=Path("runs/summary.csv"))
    args = parser.parse_args()

    md_path, csv_path = generate_markdown_and_csv(args.runs_dir, args.out_md, args.out_csv)
    print(f"REPORT_READY markdown={md_path} csv={csv_path}")


if __name__ == "__main__":
    main()
