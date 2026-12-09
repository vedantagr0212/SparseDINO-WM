"""Evaluation environments, drift diagnostics, failure taxonomy, and latency profiling."""

from __future__ import annotations

from sparsedino_wm.eval.drift_analysis import DriftHorizonPoint, DriftReport, analyze_rollout_drift
from sparsedino_wm.eval.envs import (
    EnvStepResult,
    GoalEnv,
    Mock2DKinematicEnv,
    PointMazeEnvWrapper,
    PushTEnvWrapper,
    build_env,
)
from sparsedino_wm.eval.failure_taxonomy import (
    EpisodeFailureRecord,
    build_failure_taxonomy,
    classify_episode_failure,
    export_failed_episode_mp4,
)
from sparsedino_wm.eval.profiler import LatencyProfileEntry, profile_planner_latency

__all__ = [
    "DriftHorizonPoint",
    "DriftReport",
    "EnvStepResult",
    "EpisodeFailureRecord",
    "GoalEnv",
    "LatencyProfileEntry",
    "Mock2DKinematicEnv",
    "PointMazeEnvWrapper",
    "PushTEnvWrapper",
    "analyze_rollout_drift",
    "build_env",
    "build_failure_taxonomy",
    "classify_episode_failure",
    "export_failed_episode_mp4",
    "profile_planner_latency",
]
