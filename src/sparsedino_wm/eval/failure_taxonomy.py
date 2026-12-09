"""Automated failure taxonomy classifier and failed-episode MP4/GIF exporter."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch

from sparsedino_wm.planning.mpc_controller import EpisodeRolloutTrace


@dataclass
class EpisodeFailureRecord:
    """Structured failure classification for one evaluated episode."""

    episode_id: str
    success: bool
    category: str
    contact_slip_events: int
    mean_proprio_error: float
    min_latent_cosine: float
    oscillation_reversals: int
    final_goal_distance: float
    video_path: str | None = None


def _count_distance_reversals(distances: list[float]) -> int:
    if len(distances) < 3:
        return 0
    deltas = [distances[i + 1] - distances[i] for i in range(len(distances) - 1)]
    reversals = 0
    for i in range(len(deltas) - 1):
        if (deltas[i] < -1e-4 and deltas[i + 1] > 1e-4) or (
            deltas[i] > 1e-4 and deltas[i + 1] < -1e-4
        ):
            reversals += 1
    return reversals


def export_failed_episode_mp4(
    frames: list[torch.Tensor],
    output_path: str | Path,
    fps: int = 8,
) -> Path | None:
    """Export failed-episode [3, H, W] frames to MP4 (or GIF fallback if ffmpeg unavailable)."""
    if not frames:
        return None
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    uint8_frames: list[Any] = [
        (torch.clamp(f.detach().cpu(), 0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        for f in frames
    ]
    try:
        imageio.mimsave(str(target), uint8_frames, fps=fps)
        return target
    except Exception:
        gif_target = target.with_suffix(".gif")
        try:
            imageio.mimsave(str(gif_target), uint8_frames, fps=fps)
            return gif_target
        except Exception:
            return None


def classify_episode_failure(
    trace: EpisodeRolloutTrace,
    proprio_error_threshold: float = 0.25,
    cosine_divergence_threshold: float = 0.70,
    video_dir: str | Path | None = None,
) -> EpisodeFailureRecord:
    """Classify an MPC episode outcome into success or a physical/latent failure category."""
    mean_p_err = (
        sum(trace.proprio_errors) / len(trace.proprio_errors) if trace.proprio_errors else 0.0
    )
    min_cos = min(trace.imagined_vs_actual_cos) if trace.imagined_vs_actual_cos else 1.0
    reversals = _count_distance_reversals(trace.goal_distances)

    if trace.success:
        category = "success"
    elif trace.contact_slip_events >= 2:
        category = "contact_slip"
    elif min_cos < cosine_divergence_threshold:
        category = "latent_drift_divergence"
    elif mean_p_err > proprio_error_threshold:
        category = "proprioception_sensitivity"
    else:
        category = "oscillation_or_timeout"

    saved_video: str | None = None
    if not trace.success and video_dir is not None and trace.frames:
        vid_path = Path(video_dir) / f"{trace.episode_id}_{category}.mp4"
        exported = export_failed_episode_mp4(trace.frames, vid_path)
        if exported is not None:
            saved_video = str(exported)

    return EpisodeFailureRecord(
        episode_id=trace.episode_id,
        success=trace.success,
        category=category,
        contact_slip_events=trace.contact_slip_events,
        mean_proprio_error=mean_p_err,
        min_latent_cosine=min_cos,
        oscillation_reversals=reversals,
        final_goal_distance=trace.final_goal_distance,
        video_path=saved_video,
    )


def build_failure_taxonomy(
    traces: list[EpisodeRolloutTrace],
    output_path: str | Path | None = None,
    video_dir: str | Path | None = None,
    proprio_error_threshold: float = 0.25,
    cosine_divergence_threshold: float = 0.70,
) -> dict[str, Any]:
    """Aggregate failure classifications across episodes and optionally save failure_taxonomy.json."""
    records = [
        classify_episode_failure(
            trace,
            proprio_error_threshold=proprio_error_threshold,
            cosine_divergence_threshold=cosine_divergence_threshold,
            video_dir=video_dir,
        )
        for trace in traces
    ]
    counts = Counter(r.category for r in records)
    total = max(1, len(records))
    failed_total = sum(1 for r in records if not r.success)

    payload: dict[str, Any] = {
        "total_episodes": len(records),
        "failed_episodes": failed_total,
        "success_rate": sum(1 for r in records if r.success) / total,
        "category_counts": dict(counts),
        "category_rates": {k: v / total for k, v in counts.items()},
        "records": [asdict(r) for r in records],
    }

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload
