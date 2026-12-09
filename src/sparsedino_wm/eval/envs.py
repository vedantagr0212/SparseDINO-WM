"""Unified goal-conditioned environment wrappers for PushT, PointMaze, and CPU Mock2D."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn.functional as F

from sparsedino_wm.data.feature_cache import render_2d_scene


@dataclass
class EnvStepResult:
    """Single-step environment transition payload."""

    observation: dict[str, Any]
    reward: float
    done: bool
    success: bool
    goal_distance: float
    info: dict[str, Any]


class GoalEnv(Protocol):
    """Protocol implemented by all SparseDINO-WM evaluation environments."""

    def reset(self, seed: int | None = None) -> dict[str, Any]: ...
    def step(self, action: torch.Tensor | np.ndarray) -> EnvStepResult: ...


class Mock2DKinematicEnv:
    """Deterministic 2D contact-pushing kinematic environment for fast CPU/Windows verification."""

    def __init__(
        self,
        image_size: int = 224,
        action_dim: int = 2,
        proprio_dim: int = 4,
        success_threshold: float = 0.15,
        max_steps: int = 25,
        seed: int = 42,
    ) -> None:
        self.image_size = image_size
        self.action_dim = action_dim
        self.proprio_dim = proprio_dim
        self.success_threshold = success_threshold
        self.max_steps = max_steps
        self._rng = np.random.default_rng(seed)

        self.agent = np.array([0.3, 0.3], dtype=np.float32)
        self.block = np.array([0.45, 0.45], dtype=np.float32)
        self.target = np.array([0.6, 0.6], dtype=np.float32)
        self.vel = np.zeros(2, dtype=np.float32)
        self.step_count = 0
        self._goal_frame: torch.Tensor | None = None

    def _make_proprio(self, pos: np.ndarray, vel: np.ndarray) -> torch.Tensor:
        vec = np.zeros(self.proprio_dim, dtype=np.float32)
        vec[:2] = pos
        if self.proprio_dim >= 4:
            vec[2:4] = vel
        return torch.from_numpy(vec)

    def _goal_distance(self) -> float:
        return float(np.linalg.norm(self.block - self.target))

    def _render(self) -> torch.Tensor:
        return render_2d_scene(
            torch.from_numpy(self.agent),
            torch.from_numpy(self.target),
            torch.from_numpy(self.block),
            image_size=self.image_size,
        )

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.target = self._rng.uniform(0.38, 0.68, size=(2,)).astype(np.float32)
        angle = float(self._rng.uniform(0.0, 2.0 * np.pi))
        radius = float(self._rng.uniform(max(0.22, self.success_threshold + 0.08), 0.34))
        offset = np.array([np.cos(angle) * radius, np.sin(angle) * radius], dtype=np.float32)
        self.block = np.clip(self.target + offset, 0.18, 0.82).astype(np.float32)
        dir_to_block = (self.block - self.target) / (np.linalg.norm(self.block - self.target) + 1e-6)
        self.agent = np.clip(self.block + 0.09 * dir_to_block, 0.12, 0.88).astype(np.float32)
        self.vel = np.zeros(2, dtype=np.float32)
        self.step_count = 0

        # Goal image places block cleanly at target with agent nearby
        self._goal_frame = render_2d_scene(
            torch.from_numpy(np.clip(self.target - 0.06, 0.1, 0.9)),
            torch.from_numpy(self.target),
            torch.from_numpy(self.target),
            image_size=self.image_size,
        )
        dist = self._goal_distance()
        return {
            "frame": self._render(),
            "goal_frame": self._goal_frame,
            "proprio": self._make_proprio(self.agent, self.vel),
            "goal_proprio": self._make_proprio(np.clip(self.target - 0.06, 0.1, 0.9), np.zeros(2, dtype=np.float32)),
            "goal_distance": dist,
            "success": dist <= self.success_threshold,
        }

    def step(self, action: torch.Tensor | np.ndarray) -> EnvStepResult:
        act_np = (
            action.detach().cpu().numpy() if isinstance(action, torch.Tensor) else np.asarray(action)
        ).astype(np.float32)
        act_2d = np.clip(act_np[:2], -1.0, 1.0)

        prev_block = self.block.copy()
        self.vel = 0.4 * self.vel + 0.08 * act_2d
        self.agent = np.clip(self.agent + self.vel, 0.08, 0.92)

        contact = float(np.linalg.norm(self.agent - self.block)) < 0.12
        slip = False
        if contact:
            # Occasional tangential slip if pushing orthogonally
            speed = float(np.linalg.norm(self.vel))
            if speed > 1e-4:
                push_dir = self.vel / speed
                rel = self.block - self.agent
                rel_norm = float(np.linalg.norm(rel)) + 1e-6
                alignment = float(np.dot(push_dir, rel / rel_norm))
                if alignment < 0.35:
                    slip = True
            self.block = np.clip(self.block + 0.7 * self.vel, 0.1, 0.9)

        self.step_count += 1
        dist = self._goal_distance()
        success = dist <= self.success_threshold
        done = success or (self.step_count >= self.max_steps)

        assert self._goal_frame is not None
        obs = {
            "frame": self._render(),
            "goal_frame": self._goal_frame,
            "proprio": self._make_proprio(self.agent, self.vel),
            "goal_proprio": self._make_proprio(np.clip(self.target - 0.06, 0.1, 0.9), np.zeros(2, dtype=np.float32)),
            "goal_distance": dist,
            "success": success,
        }
        return EnvStepResult(
            observation=obs,
            reward=-dist,
            done=done,
            success=success,
            goal_distance=dist,
            info={
                "contact": contact,
                "contact_slip": slip and float(np.linalg.norm(self.block - prev_block)) < 0.01,
            },
        )


class _GymRoboticsBaseWrapper:
    """Base wrapper converting Gymnasium image observations to [3, 224, 224] tensors."""

    def __init__(self, gym_env_id: str, image_size: int = 224, success_threshold: float = 0.15) -> None:
        try:
            import gymnasium as gym
        except ImportError as exc:
            raise ImportError(
                f"Gymnasium is required for {gym_env_id}. Install with `pip install -e .[gpu]`."
            ) from exc

        self._env = gym.make(gym_env_id, render_mode="rgb_array")
        self.image_size = image_size
        self.success_threshold = success_threshold
        self._goal_frame: torch.Tensor | None = None
        self._goal_proprio: torch.Tensor | None = None

    def _resize_frame(self, rgb: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255.0
        resized = F.interpolate(
            tensor.unsqueeze(0),
            size=(self.image_size, self.image_size),
            mode="bilinear",
            align_corners=False,
        )
        return resized.squeeze(0)

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        obs, _ = self._env.reset(seed=seed)
        frame = self._resize_frame(self._env.render())
        proprio = torch.zeros(4, dtype=torch.float32)
        if isinstance(obs, dict) and "observation" in obs:
            raw_p = np.asarray(obs["observation"], dtype=np.float32).reshape(-1)
            proprio[: min(4, raw_p.shape[0])] = torch.from_numpy(raw_p[: min(4, raw_p.shape[0])])
            goal_vec = np.asarray(obs.get("desired_goal", raw_p[:2]), dtype=np.float32)
            dist = float(np.linalg.norm(raw_p[: goal_vec.shape[0]] - goal_vec))
        else:
            arr = np.asarray(obs, dtype=np.float32).reshape(-1)
            proprio[: min(4, arr.shape[0])] = torch.from_numpy(arr[: min(4, arr.shape[0])])
            dist = 1.0
        self._goal_frame = frame.clone()
        self._goal_proprio = proprio.clone()
        return {
            "frame": frame,
            "goal_frame": self._goal_frame,
            "proprio": proprio,
            "goal_proprio": self._goal_proprio,
            "goal_distance": dist,
            "success": dist <= self.success_threshold,
        }

    def step(self, action: torch.Tensor | np.ndarray) -> EnvStepResult:
        act_np = action.detach().cpu().numpy() if isinstance(action, torch.Tensor) else np.asarray(action)
        obs, reward, terminated, truncated, info = self._env.step(act_np)
        frame = self._resize_frame(self._env.render())
        proprio = torch.zeros(4, dtype=torch.float32)
        if isinstance(obs, dict) and "observation" in obs:
            raw_p = np.asarray(obs["observation"], dtype=np.float32).reshape(-1)
            proprio[: min(4, raw_p.shape[0])] = torch.from_numpy(raw_p[: min(4, raw_p.shape[0])])
            goal_vec = np.asarray(obs.get("desired_goal", raw_p[:2]), dtype=np.float32)
            dist = float(np.linalg.norm(raw_p[: goal_vec.shape[0]] - goal_vec))
        else:
            arr = np.asarray(obs, dtype=np.float32).reshape(-1)
            proprio[: min(4, arr.shape[0])] = torch.from_numpy(arr[: min(4, arr.shape[0])])
            dist = float(-reward)
        success = bool(info.get("is_success", dist <= self.success_threshold))
        assert self._goal_frame is not None and self._goal_proprio is not None
        return EnvStepResult(
            observation={
                "frame": frame,
                "goal_frame": self._goal_frame,
                "proprio": proprio,
                "goal_proprio": self._goal_proprio,
                "goal_distance": dist,
                "success": success,
            },
            reward=float(reward),
            done=bool(terminated or truncated or success),
            success=success,
            goal_distance=dist,
            info=dict(info),
        )


class PushTEnvWrapper(_GymRoboticsBaseWrapper):
    """PushT environment wrapper (for Linux GPU evaluation)."""

    def __init__(self, image_size: int = 224, success_threshold: float = 0.15) -> None:
        super().__init__("gym_pusht/PushT-v0", image_size=image_size, success_threshold=success_threshold)


class PointMazeEnvWrapper(_GymRoboticsBaseWrapper):
    """PointMaze environment wrapper (for Linux GPU evaluation)."""

    def __init__(self, image_size: int = 224, success_threshold: float = 0.15) -> None:
        super().__init__("PointMaze_UMaze-v3", image_size=image_size, success_threshold=success_threshold)


def build_env(
    env_name: str,
    image_size: int = 224,
    success_threshold: float = 0.15,
    max_steps: int = 25,
    seed: int = 42,
) -> GoalEnv:
    """Instantiate a goal-conditioned environment by name."""
    key = env_name.lower()
    if key in {"mock", "mock_2d", "synthetic"}:
        return Mock2DKinematicEnv(
            image_size=image_size,
            success_threshold=success_threshold,
            max_steps=max_steps,
            seed=seed,
        )
    if key == "pusht":
        return PushTEnvWrapper(image_size=image_size, success_threshold=success_threshold)
    if key == "pointmaze":
        return PointMazeEnvWrapper(image_size=image_size, success_threshold=success_threshold)
    raise ValueError(f"Unknown env_name: {env_name}")
