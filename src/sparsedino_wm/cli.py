"""CLI entrypoint to resolve Hydra configs and initialize tracked runs."""

from __future__ import annotations

import hydra
from omegaconf import DictConfig

from sparsedino_wm.utils.config import default_config_dir, patch_hydra_argparse
from sparsedino_wm.utils.seeding import seed_everything
from sparsedino_wm.utils.tracking import ExperimentTracker

patch_hydra_argparse()


@hydra.main(version_base=None, config_path=str(default_config_dir()), config_name="config")
def main(cfg: DictConfig) -> None:
    """Resolve Hydra config, seed RNGs, dump config_resolved.yaml, and log initial status."""
    seed_everything(int(cfg.seed), deterministic=bool(cfg.deterministic))
    with ExperimentTracker(cfg) as tracker:
        tracker.log_metrics({"status": 1.0}, step=0, split="init")
        print(f"RUN_DIR={tracker.run_dir}")
        print(f"CONFIG_RESOLVED={tracker.config_path}")


if __name__ == "__main__":
    main()
