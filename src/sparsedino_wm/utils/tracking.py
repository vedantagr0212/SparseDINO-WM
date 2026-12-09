"""Experiment tracking with Git SHA capture, resolved Hydra YAML dumps, JSONL, and optional W&B."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import Any

from omegaconf import DictConfig, OmegaConf


def get_git_sha(repo_dir: Path | str | None = None) -> str:
    """Return the current short Git SHA (with '-dirty' suffix if modified), or 'nogit'."""
    cwd = str(repo_dir) if repo_dir is not None else None
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"{sha}-dirty" if status else sha
    except (subprocess.SubprocessError, OSError):
        return "nogit"


def generate_run_id(prefix: str = "run", git_sha: str | None = None) -> str:
    """Generate a unique timestamped run identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    sha = git_sha if git_sha is not None else get_git_sha()
    clean_sha = sha.replace("-dirty", "")
    return f"{prefix}_{stamp}_{clean_sha}"


def _to_json_safe(value: Any) -> Any:
    """Convert tensors, paths, or scalar-like values to JSON-serializable primitives."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if hasattr(value, "item"):
        return value.item()
    return str(value)


class ExperimentTracker:
    """Local JSONL + Hydra config + Git SHA tracker with optional W&B mirroring."""

    def __init__(
        self,
        cfg: DictConfig | dict[str, Any],
        output_dir: str | Path | None = None,
        run_id: str | None = None,
        use_wandb: bool | None = None,
    ) -> None:
        self.cfg: DictConfig = (
            cfg if isinstance(cfg, DictConfig) else OmegaConf.create(cfg)
        )
        self.git_sha = get_git_sha()

        resolved_output = output_dir or OmegaConf.select(self.cfg, "output_dir", default="runs")
        resolved_run_id = run_id or OmegaConf.select(self.cfg, "run_id", default=None)
        if not resolved_run_id:
            resolved_run_id = generate_run_id(git_sha=self.git_sha)

        self.run_id = str(resolved_run_id)
        self.run_dir = Path(str(resolved_output)) / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.config_path = self.run_dir / "config_resolved.yaml"
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.metadata_path = self.run_dir / "metadata.json"

        resolved_yaml = OmegaConf.to_yaml(self.cfg, resolve=True)
        self.config_path.write_text(resolved_yaml, encoding="utf-8")

        metadata = {
            "run_id": self.run_id,
            "git_sha": self.git_sha,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "seed": OmegaConf.select(self.cfg, "seed", default=None),
            "device": OmegaConf.select(self.cfg, "device", default="auto"),
        }
        self.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        self._metrics_file = self.metrics_path.open("a", encoding="utf-8")
        self._wandb_run: Any = None

        wandb_flag = (
            use_wandb
            if use_wandb is not None
            else bool(OmegaConf.select(self.cfg, "tracking.use_wandb", default=False))
        )
        if wandb_flag:
            self._init_wandb()

    def _init_wandb(self) -> None:
        try:
            import wandb
        except ImportError:
            return
        project = OmegaConf.select(self.cfg, "tracking.wandb_project", default="sparsedino-wm")
        entity = OmegaConf.select(self.cfg, "tracking.wandb_entity", default=None)
        config_dict = OmegaConf.to_container(self.cfg, resolve=True)
        self._wandb_run = wandb.init(
            project=str(project),
            entity=entity,
            name=self.run_id,
            config=config_dict if isinstance(config_dict, dict) else {},
        )

    def log_metrics(
        self,
        metrics: dict[str, Any],
        step: int | None = None,
        split: str = "train",
    ) -> dict[str, Any]:
        """Append a structured metric record to metrics.jsonl (and W&B if enabled)."""
        record: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "git_sha": self.git_sha,
            "split": split,
            "step": step,
        }
        for key, value in metrics.items():
            record[key] = _to_json_safe(value)

        self._metrics_file.write(json.dumps(record) + "\n")
        self._metrics_file.flush()

        if self._wandb_run is not None:
            prefixed = {f"{split}/{k}": _to_json_safe(v) for k, v in metrics.items()}
            self._wandb_run.log(prefixed, step=step)

        return record

    def save_json(self, filename: str, payload: dict[str, Any]) -> Path:
        """Write a JSON artifact inside the current run directory."""
        target = self.run_dir / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(_to_json_safe(payload), indent=2), encoding="utf-8")
        return target

    def close(self) -> None:
        """Flush and close open log handles."""
        if not self._metrics_file.closed:
            self._metrics_file.flush()
            self._metrics_file.close()
        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None

    def __enter__(self) -> ExperimentTracker:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
