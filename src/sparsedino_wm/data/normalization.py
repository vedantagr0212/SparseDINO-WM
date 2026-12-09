"""Per-environment action and proprioception normalization with JSON serialization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass
class RunningStats:
    """Mean/std and min/max statistics for a fixed-dimension vector."""

    mean: torch.Tensor
    std: torch.Tensor
    min_val: torch.Tensor
    max_val: torch.Tensor

    @classmethod
    def from_tensor(cls, x: torch.Tensor, eps: float = 1e-6) -> RunningStats:
        """Compute statistics over all leading dimensions except the feature dim."""
        flat = x.detach().float().reshape(-1, x.shape[-1])
        mean = flat.mean(dim=0)
        std = flat.std(dim=0, unbiased=False).clamp_min(eps)
        min_val = flat.min(dim=0).values
        max_val = flat.max(dim=0).values
        return cls(mean=mean, std=std, min_val=min_val, max_val=max_val)

    def normalize(self, x: torch.Tensor, mode: str = "zscore") -> torch.Tensor:
        if mode == "zscore":
            mean = self.mean.to(device=x.device, dtype=x.dtype)
            std = self.std.to(device=x.device, dtype=x.dtype)
            return (x - mean) / std
        if mode == "minmax":
            min_v = self.min_val.to(device=x.device, dtype=x.dtype)
            max_v = self.max_val.to(device=x.device, dtype=x.dtype)
            span = (max_v - min_v).clamp_min(1e-6)
            return 2.0 * (x - min_v) / span - 1.0
        raise ValueError(f"Unsupported normalization mode: {mode}")

    def unnormalize(self, x: torch.Tensor, mode: str = "zscore") -> torch.Tensor:
        if mode == "zscore":
            mean = self.mean.to(device=x.device, dtype=x.dtype)
            std = self.std.to(device=x.device, dtype=x.dtype)
            return x * std + mean
        if mode == "minmax":
            min_v = self.min_val.to(device=x.device, dtype=x.dtype)
            max_v = self.max_val.to(device=x.device, dtype=x.dtype)
            span = (max_v - min_v).clamp_min(1e-6)
            return 0.5 * (x + 1.0) * span + min_v
        raise ValueError(f"Unsupported normalization mode: {mode}")

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "mean": [float(v) for v in self.mean.tolist()],
            "std": [float(v) for v in self.std.tolist()],
            "min_val": [float(v) for v in self.min_val.tolist()],
            "max_val": [float(v) for v in self.max_val.tolist()],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, list[float]]) -> RunningStats:
        return cls(
            mean=torch.tensor(payload["mean"], dtype=torch.float32),
            std=torch.tensor(payload["std"], dtype=torch.float32),
            min_val=torch.tensor(payload["min_val"], dtype=torch.float32),
            max_val=torch.tensor(payload["max_val"], dtype=torch.float32),
        )


class EnvNormalizer:
    """Action and proprioception normalizer serialized per environment."""

    def __init__(
        self,
        env_name: str,
        action_stats: RunningStats,
        proprio_stats: RunningStats,
        mode: str = "zscore",
    ) -> None:
        self.env_name = env_name
        self.action_stats = action_stats
        self.proprio_stats = proprio_stats
        self.mode = mode

    @classmethod
    def fit(
        cls,
        env_name: str,
        actions: torch.Tensor,
        proprio: torch.Tensor,
        mode: str = "zscore",
        eps: float = 1e-6,
    ) -> EnvNormalizer:
        return cls(
            env_name=env_name,
            action_stats=RunningStats.from_tensor(actions, eps=eps),
            proprio_stats=RunningStats.from_tensor(proprio, eps=eps),
            mode=mode,
        )

    def normalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return self.action_stats.normalize(actions, mode=self.mode)

    def unnormalize_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return self.action_stats.unnormalize(actions, mode=self.mode)

    def normalize_proprio(self, proprio: torch.Tensor) -> torch.Tensor:
        return self.proprio_stats.normalize(proprio, mode=self.mode)

    def unnormalize_proprio(self, proprio: torch.Tensor) -> torch.Tensor:
        return self.proprio_stats.unnormalize(proprio, mode=self.mode)

    def to_dict(self) -> dict[str, Any]:
        return {
            "env_name": self.env_name,
            "mode": self.mode,
            "action_stats": self.action_stats.to_dict(),
            "proprio_stats": self.proprio_stats.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EnvNormalizer:
        return cls(
            env_name=str(payload["env_name"]),
            mode=str(payload["mode"]),
            action_stats=RunningStats.from_dict(payload["action_stats"]),
            proprio_stats=RunningStats.from_dict(payload["proprio_stats"]),
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> EnvNormalizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)
