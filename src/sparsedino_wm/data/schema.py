"""Unified trajectory schemas for video-action episodes and latent batches."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class EpisodeRecord:
    """Single continuous trajectory episode with aligned timestamps."""

    episode_id: str
    env_name: str
    actions: torch.Tensor  # [T, D_a]
    proprio: torch.Tensor  # [T, D_p]
    frames: torch.Tensor | None = None  # [T, 3, H, W]
    patch_tokens: torch.Tensor | None = None  # [T, N_p, D]
    cls_tokens: torch.Tensor | None = None  # [T, D]
    timesteps: torch.Tensor | None = None  # [T]

    def __post_init__(self) -> None:
        self.validate()

    @property
    def length(self) -> int:
        return int(self.actions.shape[0])

    def validate(self) -> None:
        if self.actions.ndim != 2:
            raise ValueError(f"Expected actions [T, D_a], got {tuple(self.actions.shape)}")
        t_len = self.actions.shape[0]
        if self.proprio.ndim != 2 or self.proprio.shape[0] != t_len:
            raise ValueError(
                f"Expected proprio [{t_len}, D_p], got {tuple(self.proprio.shape)}"
            )
        if self.frames is not None and (
            self.frames.ndim != 4 or self.frames.shape[0] != t_len or self.frames.shape[1] != 3
        ):
            raise ValueError(
                f"Expected frames [{t_len}, 3, H, W], got {tuple(self.frames.shape)}"
            )
        if self.patch_tokens is not None and (
            self.patch_tokens.ndim != 3 or self.patch_tokens.shape[0] != t_len
        ):
            raise ValueError(
                f"Expected patch_tokens [{t_len}, N_p, D], got {tuple(self.patch_tokens.shape)}"
            )
        if self.cls_tokens is not None and (
            self.cls_tokens.ndim != 2 or self.cls_tokens.shape[0] != t_len
        ):
            raise ValueError(
                f"Expected cls_tokens [{t_len}, D], got {tuple(self.cls_tokens.shape)}"
            )
        if self.timesteps is not None:
            if self.timesteps.ndim != 1 or self.timesteps.shape[0] != t_len:
                raise ValueError(
                    f"Expected timesteps [{t_len}], got {tuple(self.timesteps.shape)}"
                )
        else:
            self.timesteps = torch.arange(t_len, dtype=torch.long)

    def slice_window(self, start: int, length: int) -> EpisodeRecord:
        """Return a contiguous sub-trajectory [start : start + length] within this episode."""
        end = start + length
        if start < 0 or end > self.length:
            raise IndexError(
                f"Window [{start}, {end}) out of bounds for episode {self.episode_id} (T={self.length})"
            )
        return EpisodeRecord(
            episode_id=self.episode_id,
            env_name=self.env_name,
            actions=self.actions[start:end],
            proprio=self.proprio[start:end],
            frames=self.frames[start:end] if self.frames is not None else None,
            patch_tokens=self.patch_tokens[start:end] if self.patch_tokens is not None else None,
            cls_tokens=self.cls_tokens[start:end] if self.cls_tokens is not None else None,
            timesteps=self.timesteps[start:end] if self.timesteps is not None else None,
        )


@dataclass
class TrajectoryBatch:
    """Batched trajectory tensor container [B, T, ...]."""

    actions: torch.Tensor  # [B, T, D_a]
    proprio: torch.Tensor  # [B, T, D_p]
    episode_ids: tuple[str, ...]
    frames: torch.Tensor | None = None  # [B, T, 3, H, W]
    patch_tokens: torch.Tensor | None = None  # [B, T, N_p, D]
    cls_tokens: torch.Tensor | None = None  # [B, T, D]
    timesteps: torch.Tensor | None = None  # [B, T]

    def __post_init__(self) -> None:
        self.validate()

    @property
    def batch_size(self) -> int:
        return int(self.actions.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.actions.shape[1])

    def validate(self) -> None:
        if self.actions.ndim != 3:
            raise ValueError(f"Expected actions [B, T, D_a], got {tuple(self.actions.shape)}")
        bsz, seq_len, _ = self.actions.shape
        if self.proprio.shape[:2] != (bsz, seq_len):
            raise ValueError(
                f"Expected proprio [{bsz}, {seq_len}, D_p], got {tuple(self.proprio.shape)}"
            )
        if len(self.episode_ids) != bsz:
            raise ValueError(
                f"Expected {bsz} episode_ids, got {len(self.episode_ids)}"
            )
        if self.frames is not None and (
            self.frames.ndim != 5 or self.frames.shape[:3] != (bsz, seq_len, 3)
        ):
            raise ValueError(
                f"Expected frames [{bsz}, {seq_len}, 3, H, W], got {tuple(self.frames.shape)}"
            )
        if self.patch_tokens is not None and (
            self.patch_tokens.ndim != 4 or self.patch_tokens.shape[:2] != (bsz, seq_len)
        ):
            raise ValueError(
                f"Expected patch_tokens [{bsz}, {seq_len}, N_p, D], got {tuple(self.patch_tokens.shape)}"
            )
        if self.cls_tokens is not None and (
            self.cls_tokens.ndim != 3 or self.cls_tokens.shape[:2] != (bsz, seq_len)
        ):
            raise ValueError(
                f"Expected cls_tokens [{bsz}, {seq_len}, D], got {tuple(self.cls_tokens.shape)}"
            )
        if self.timesteps is not None and self.timesteps.shape != (bsz, seq_len):
            raise ValueError(
                f"Expected timesteps [{bsz}, {seq_len}], got {tuple(self.timesteps.shape)}"
            )

    def to(self, device: torch.device | str) -> TrajectoryBatch:
        """Move all present tensors to the target device."""
        return TrajectoryBatch(
            actions=self.actions.to(device),
            proprio=self.proprio.to(device),
            episode_ids=self.episode_ids,
            frames=self.frames.to(device) if self.frames is not None else None,
            patch_tokens=self.patch_tokens.to(device) if self.patch_tokens is not None else None,
            cls_tokens=self.cls_tokens.to(device) if self.cls_tokens is not None else None,
            timesteps=self.timesteps.to(device) if self.timesteps is not None else None,
        )


def collate_trajectory_batches(records: list[EpisodeRecord]) -> TrajectoryBatch:
    """Collate equal-length EpisodeRecords into a TrajectoryBatch."""
    if not records:
        raise ValueError("Cannot collate an empty list of EpisodeRecord.")

    frames_list = [r.frames for r in records if r.frames is not None]
    patch_list = [r.patch_tokens for r in records if r.patch_tokens is not None]
    cls_list = [r.cls_tokens for r in records if r.cls_tokens is not None]
    time_list = [r.timesteps for r in records if r.timesteps is not None]

    return TrajectoryBatch(
        actions=torch.stack([r.actions for r in records], dim=0),
        proprio=torch.stack([r.proprio for r in records], dim=0),
        episode_ids=tuple(r.episode_id for r in records),
        frames=torch.stack(frames_list, dim=0) if len(frames_list) == len(records) else None,
        patch_tokens=torch.stack(patch_list, dim=0) if len(patch_list) == len(records) else None,
        cls_tokens=torch.stack(cls_list, dim=0) if len(cls_list) == len(records) else None,
        timesteps=torch.stack(time_list, dim=0) if len(time_list) == len(records) else None,
    )
