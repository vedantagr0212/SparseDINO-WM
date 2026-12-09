"""Strict episode-ID-level dataset splitting to prevent frame-level leakage."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EpisodeSplit:
    """Disjoint episode ID lists for train, val, and test splits."""

    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]

    def __post_init__(self) -> None:
        self.assert_disjoint()

    def assert_disjoint(self) -> None:
        train_set = set(self.train)
        val_set = set(self.val)
        test_set = set(self.test)
        if train_set & val_set:
            raise AssertionError(f"Episode leakage between train and val: {train_set & val_set}")
        if train_set & test_set:
            raise AssertionError(f"Episode leakage between train and test: {train_set & test_set}")
        if val_set & test_set:
            raise AssertionError(f"Episode leakage between val and test: {val_set & test_set}")


def split_episodes_by_id(
    episode_ids: Sequence[str],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> EpisodeSplit:
    """Deterministically partition unique episode IDs into disjoint train/val/test splits.

    Guarantees at least one episode per split when ``len(unique_ids) >= 3`` and asserts
    strict zero overlap across all splits.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio:.6f}"
        )

    unique_ids = sorted(set(episode_ids))
    if len(unique_ids) != len(episode_ids):
        raise ValueError("Duplicate episode_id detected in episode_ids input.")
    if len(unique_ids) < 3:
        raise ValueError(f"Need at least 3 unique episodes for 3-way split, got {len(unique_ids)}")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_ids))
    shuffled = [unique_ids[int(i)] for i in perm]

    n_total = len(shuffled)
    n_val = max(1, int(round(n_total * val_ratio)))
    n_test = max(1, int(round(n_total * test_ratio)))
    n_train = n_total - n_val - n_test
    if n_train < 1:
        n_train = 1
        remaining = n_total - 1
        n_val = max(1, remaining // 2)
        n_test = remaining - n_val

    train_ids = tuple(shuffled[:n_train])
    val_ids = tuple(shuffled[n_train : n_train + n_val])
    test_ids = tuple(shuffled[n_train + n_val :])
    return EpisodeSplit(train=train_ids, val=val_ids, test=test_ids)
