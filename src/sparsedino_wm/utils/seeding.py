"""Deterministic seeding utilities across Python, NumPy, PyTorch, and DataLoaders."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = True) -> int:
    """Lock RNG seeds across stdlib random, NumPy, PyTorch CPU/CUDA, and CuDNN.

    Args:
        seed: Integer random seed.
        deterministic: Whether to enable deterministic PyTorch algorithms and CuDNN flags.

    Returns:
        The applied seed value.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)

    return seed


def seed_worker(worker_id: int) -> None:
    """Deterministic DataLoader worker initialization function."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Create a seeded PyTorch CPU generator for reproducible sampling and DataLoaders."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve 'auto' or explicit device string to a torch.device."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)
