"""SparseDINO-WM: Action-Conditioned Latent World Model & Receding-Horizon MPC Planner."""

from __future__ import annotations

from sparsedino_wm.utils.config import patch_hydra_argparse

patch_hydra_argparse()

__version__ = "0.1.0"
__all__ = ["__version__", "patch_hydra_argparse"]
