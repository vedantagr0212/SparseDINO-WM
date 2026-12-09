"""Offline HDF5/NPZ latent sequence writer/reader and deterministic 2D synthetic data."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from sparsedino_wm.data.normalization import EnvNormalizer
from sparsedino_wm.data.schema import EpisodeRecord, TrajectoryBatch, collate_trajectory_batches
from sparsedino_wm.data.splits import EpisodeSplit, split_episodes_by_id
from sparsedino_wm.models.encoder import BaseVisionEncoder, MockDINOv2Encoder


def render_2d_scene(
    agent_xy: torch.Tensor,
    target_xy: torch.Tensor,
    block_xy: torch.Tensor,
    image_size: int = 224,
) -> torch.Tensor:
    """Render a deterministic synthetic 2D PushT/PointMaze-style RGB frame [3, H, W] in [0, 1]."""
    coords = torch.linspace(0.0, 1.0, image_size, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")

    # Background grid texture so spatial patches carry rich geometric context
    grid_pattern = 0.08 * (
        torch.sin(xx * 8.0 * np.pi) * torch.cos(yy * 8.0 * np.pi) + 1.0
    )
    img = torch.stack(
        [
            0.12 + 0.5 * grid_pattern,
            0.14 + 0.4 * grid_pattern,
            0.18 + 0.5 * grid_pattern,
        ],
        dim=0,
    )

    # Target zone (green ring/disc)
    dist_target = (xx - target_xy[0]) ** 2 + (yy - target_xy[1]) ** 2
    target_mask = torch.exp(-dist_target / (2.0 * 0.055**2))
    img[1] = torch.clamp(img[1] + 0.75 * target_mask, 0.0, 1.0)

    # Object / block (amber-red square/gaussian)
    dist_block = torch.maximum((xx - block_xy[0]).abs(), (yy - block_xy[1]).abs())
    block_mask = (dist_block < 0.065).float()
    img[0] = torch.where(block_mask > 0, torch.tensor(0.92), img[0])
    img[1] = torch.where(block_mask > 0, torch.tensor(0.45), img[1])
    img[2] = torch.where(block_mask > 0, torch.tensor(0.15), img[2])

    # Agent / end-effector puck (bright cyan-blue disc)
    dist_agent = (xx - agent_xy[0]) ** 2 + (yy - agent_xy[1]) ** 2
    agent_mask = (dist_agent < 0.042**2).float()
    img[0] = torch.where(agent_mask > 0, torch.tensor(0.15), img[0])
    img[1] = torch.where(agent_mask > 0, torch.tensor(0.75), img[1])
    img[2] = torch.where(agent_mask > 0, torch.tensor(0.95), img[2])

    return img


def generate_synthetic_episodes(
    num_episodes: int = 20,
    episode_length: int = 16,
    image_size: int = 224,
    action_dim: int = 2,
    proprio_dim: int = 4,
    env_name: str = "mock_2d",
    seed: int = 42,
    encoder: BaseVisionEncoder | None = None,
    include_frames: bool = True,
) -> list[EpisodeRecord]:
    """Generate deterministic continuous 2D video-action episodes with optional cached latents."""
    rng = np.random.default_rng(seed)
    episodes: list[EpisodeRecord] = []

    for idx in range(num_episodes):
        ep_id = f"{env_name}_ep_{idx:04d}"
        agent = rng.uniform(0.2, 0.8, size=(2,)).astype(np.float32)
        block = rng.uniform(0.25, 0.75, size=(2,)).astype(np.float32)
        target = rng.uniform(0.25, 0.75, size=(2,)).astype(np.float32)
        vel = np.zeros(2, dtype=np.float32)

        frames_list: list[torch.Tensor] = []
        proprio_list: list[torch.Tensor] = []
        actions_list: list[torch.Tensor] = []

        for _t in range(episode_length):
            # Smooth exploratory + goal-biased actions
            to_block = block - agent
            to_target = target - block
            action_2d = np.clip(
                0.45 * to_block + 0.35 * to_target + rng.normal(0.0, 0.25, size=(2,)),
                -1.0,
                1.0,
            ).astype(np.float32)
            if action_dim > 2:
                extra = rng.uniform(-0.5, 0.5, size=(action_dim - 2,)).astype(np.float32)
                action = np.concatenate([action_2d, extra], axis=0)
            else:
                action = action_2d[:action_dim]

            proprio_vec = np.zeros(proprio_dim, dtype=np.float32)
            proprio_vec[0:2] = agent
            if proprio_dim >= 4:
                proprio_vec[2:4] = vel

            frame = render_2d_scene(
                torch.from_numpy(agent),
                torch.from_numpy(target),
                torch.from_numpy(block),
                image_size=image_size,
            )
            frames_list.append(frame)
            proprio_list.append(torch.from_numpy(proprio_vec.copy()))
            actions_list.append(torch.from_numpy(action.copy()))

            # Step simple contact-coupled 2D kinematics
            vel = 0.4 * vel + 0.08 * action_2d
            agent = np.clip(agent + vel, 0.08, 0.92)
            if np.linalg.norm(agent - block) < 0.11:
                block = np.clip(block + 0.7 * vel, 0.1, 0.9)

        frames_t = torch.stack(frames_list, dim=0)
        proprio_t = torch.stack(proprio_list, dim=0)
        actions_t = torch.stack(actions_list, dim=0)

        patch_tokens: torch.Tensor | None = None
        cls_tokens: torch.Tensor | None = None
        if encoder is not None:
            enc_out = encoder(frames_t.unsqueeze(0))
            patch_tokens = enc_out.patch_tokens.squeeze(0).cpu()
            cls_tokens = enc_out.cls_tokens.squeeze(0).cpu()

        episodes.append(
            EpisodeRecord(
                episode_id=ep_id,
                env_name=env_name,
                actions=actions_t,
                proprio=proprio_t,
                frames=frames_t if include_frames else None,
                patch_tokens=patch_tokens,
                cls_tokens=cls_tokens,
                timesteps=torch.arange(episode_length, dtype=torch.long),
            )
        )

    return episodes


def save_cached_episodes(
    episodes: Sequence[EpisodeRecord],
    path: str | Path,
    fmt: str = "hdf5",
) -> Path:
    """Persist encoded episodes to HDF5 or NPZ preserving exact episode boundaries and timesteps."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fmt_lower = fmt.lower()

    if fmt_lower in {"h5", "hdf5"}:
        with h5py.File(target, "w") as handle:
            handle.attrs["episode_ids"] = [ep.episode_id for ep in episodes]
            for ep in episodes:
                grp = handle.create_group(ep.episode_id)
                grp.attrs["env_name"] = ep.env_name
                grp.create_dataset("actions", data=ep.actions.cpu().numpy())
                grp.create_dataset("proprio", data=ep.proprio.cpu().numpy())
                if ep.timesteps is not None:
                    grp.create_dataset("timesteps", data=ep.timesteps.cpu().numpy())
                if ep.patch_tokens is not None:
                    grp.create_dataset("patch_tokens", data=ep.patch_tokens.cpu().numpy())
                if ep.cls_tokens is not None:
                    grp.create_dataset("cls_tokens", data=ep.cls_tokens.cpu().numpy())
        return target

    if fmt_lower == "npz":
        arrays: dict[str, np.ndarray] = {
            "episode_ids": np.array([ep.episode_id for ep in episodes]),
            "env_names": np.array([ep.env_name for ep in episodes]),
        }
        for i, ep in enumerate(episodes):
            arrays[f"ep_{i}_actions"] = ep.actions.cpu().numpy()
            arrays[f"ep_{i}_proprio"] = ep.proprio.cpu().numpy()
            if ep.timesteps is not None:
                arrays[f"ep_{i}_timesteps"] = ep.timesteps.cpu().numpy()
            if ep.patch_tokens is not None:
                arrays[f"ep_{i}_patch_tokens"] = ep.patch_tokens.cpu().numpy()
            if ep.cls_tokens is not None:
                arrays[f"ep_{i}_cls_tokens"] = ep.cls_tokens.cpu().numpy()
        np.savez_compressed(target, **arrays)  # type: ignore[arg-type]
        return target

    raise ValueError(f"Unsupported cache format: {fmt}")


def load_cached_episodes(
    path: str | Path,
    episode_ids: Sequence[str] | None = None,
    fmt: str | None = None,
) -> list[EpisodeRecord]:
    """Load cached EpisodeRecords from HDF5 or NPZ, optionally filtered by episode_ids."""
    src = Path(path)
    resolved_fmt = fmt.lower() if fmt else src.suffix.lstrip(".").lower()
    allowed = set(episode_ids) if episode_ids is not None else None
    records: list[EpisodeRecord] = []

    if resolved_fmt in {"h5", "hdf5"}:
        with h5py.File(src, "r") as handle:
            raw_ids = [
                eid.decode("utf-8") if isinstance(eid, bytes) else str(eid)
                for eid in handle.attrs["episode_ids"]
            ]
            for eid in raw_ids:
                if allowed is not None and eid not in allowed:
                    continue
                grp = handle[eid]
                records.append(
                    EpisodeRecord(
                        episode_id=eid,
                        env_name=str(grp.attrs["env_name"]),
                        actions=torch.from_numpy(np.asarray(grp["actions"])),
                        proprio=torch.from_numpy(np.asarray(grp["proprio"])),
                        timesteps=(
                            torch.from_numpy(np.asarray(grp["timesteps"]))
                            if "timesteps" in grp
                            else None
                        ),
                        patch_tokens=(
                            torch.from_numpy(np.asarray(grp["patch_tokens"]))
                            if "patch_tokens" in grp
                            else None
                        ),
                        cls_tokens=(
                            torch.from_numpy(np.asarray(grp["cls_tokens"]))
                            if "cls_tokens" in grp
                            else None
                        ),
                    )
                )
        return records

    if resolved_fmt == "npz":
        with np.load(src, allow_pickle=False) as data:
            all_ids = [str(eid) for eid in data["episode_ids"].tolist()]
            env_names = [str(name) for name in data["env_names"].tolist()]
            for i, eid in enumerate(all_ids):
                if allowed is not None and eid not in allowed:
                    continue
                records.append(
                    EpisodeRecord(
                        episode_id=eid,
                        env_name=env_names[i],
                        actions=torch.from_numpy(data[f"ep_{i}_actions"]),
                        proprio=torch.from_numpy(data[f"ep_{i}_proprio"]),
                        timesteps=(
                            torch.from_numpy(data[f"ep_{i}_timesteps"])
                            if f"ep_{i}_timesteps" in data
                            else None
                        ),
                        patch_tokens=(
                            torch.from_numpy(data[f"ep_{i}_patch_tokens"])
                            if f"ep_{i}_patch_tokens" in data
                            else None
                        ),
                        cls_tokens=(
                            torch.from_numpy(data[f"ep_{i}_cls_tokens"])
                            if f"ep_{i}_cls_tokens" in data
                            else None
                        ),
                    )
                )
        return records

    raise ValueError(f"Unsupported cache format: {resolved_fmt}")


class LatentSequenceDataset(Dataset[EpisodeRecord]):
    """Episode-safe sliding-window dataset producing strictly aligned latent-action slices."""

    def __init__(
        self,
        episodes: Sequence[EpisodeRecord],
        seq_len: int = 6,
        normalizer: EnvNormalizer | None = None,
    ) -> None:
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2 for (z_t, a_t) -> z_{{t+1}}, got {seq_len}")
        self.episodes = list(episodes)
        self.seq_len = seq_len
        self.normalizer = normalizer
        self._index: list[tuple[int, int]] = []

        for ep_idx, ep in enumerate(self.episodes):
            if ep.patch_tokens is None:
                raise ValueError(f"Episode {ep.episode_id} is missing cached patch_tokens.")
            max_start = ep.length - seq_len
            for start in range(max(0, max_start + 1)):
                self._index.append((ep_idx, start))

        if not self._index:
            raise ValueError(f"No valid windows of length {seq_len} found across {len(self.episodes)} episodes.")

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> EpisodeRecord:
        ep_idx, start = self._index[idx]
        window = self.episodes[ep_idx].slice_window(start, self.seq_len)
        if self.normalizer is not None:
            return EpisodeRecord(
                episode_id=window.episode_id,
                env_name=window.env_name,
                actions=self.normalizer.normalize_actions(window.actions),
                proprio=self.normalizer.normalize_proprio(window.proprio),
                frames=window.frames,
                patch_tokens=window.patch_tokens,
                cls_tokens=window.cls_tokens,
                timesteps=window.timesteps,
            )
        return window


def collate_latent_dataset(batch: Sequence[EpisodeRecord]) -> TrajectoryBatch:
    """PyTorch DataLoader collate_fn returning a TrajectoryBatch."""
    return collate_trajectory_batches(list(batch))


def build_synthetic_cached_dataset(
    num_episodes: int = 20,
    episode_length: int = 16,
    seq_len: int = 6,
    image_size: int = 224,
    action_dim: int = 2,
    proprio_dim: int = 4,
    env_name: str = "mock_2d",
    seed: int = 42,
    encoder: BaseVisionEncoder | None = None,
) -> tuple[
    dict[str, LatentSequenceDataset],
    EpisodeSplit,
    EnvNormalizer,
    list[EpisodeRecord],
]:
    """Build episode-split train/val/test LatentSequenceDatasets + fitted EnvNormalizer."""
    enc = encoder if encoder is not None else MockDINOv2Encoder(image_size=image_size, seed=seed)
    episodes = generate_synthetic_episodes(
        num_episodes=num_episodes,
        episode_length=episode_length,
        image_size=image_size,
        action_dim=action_dim,
        proprio_dim=proprio_dim,
        env_name=env_name,
        seed=seed,
        encoder=enc,
        include_frames=False,
    )
    split = split_episodes_by_id([ep.episode_id for ep in episodes], seed=seed)
    ep_map = {ep.episode_id: ep for ep in episodes}

    train_eps = [ep_map[eid] for eid in split.train]
    val_eps = [ep_map[eid] for eid in split.val]
    test_eps = [ep_map[eid] for eid in split.test]

    train_actions = torch.cat([ep.actions for ep in train_eps], dim=0)
    train_proprio = torch.cat([ep.proprio for ep in train_eps], dim=0)
    normalizer = EnvNormalizer.fit(env_name=env_name, actions=train_actions, proprio=train_proprio)

    datasets = {
        "train": LatentSequenceDataset(train_eps, seq_len=seq_len, normalizer=normalizer),
        "val": LatentSequenceDataset(val_eps, seq_len=seq_len, normalizer=normalizer),
        "test": LatentSequenceDataset(test_eps, seq_len=seq_len, normalizer=normalizer),
    }
    return datasets, split, normalizer, episodes
