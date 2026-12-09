"""Train the causal latent dynamics ViT world model from Hydra configuration."""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from sparsedino_wm.data.feature_cache import (
    LatentSequenceDataset,
    build_synthetic_cached_dataset,
    collate_latent_dataset,
    load_cached_episodes,
)
from sparsedino_wm.data.normalization import EnvNormalizer
from sparsedino_wm.data.splits import split_episodes_by_id
from sparsedino_wm.engine.trainer import DynamicsTrainer, build_dynamics_from_cfg
from sparsedino_wm.models.encoder import build_encoder
from sparsedino_wm.utils.config import default_config_dir, patch_hydra_argparse
from sparsedino_wm.utils.seeding import make_generator, resolve_device, seed_everything, seed_worker
from sparsedino_wm.utils.tracking import ExperimentTracker

patch_hydra_argparse()


def run_training(cfg: DictConfig) -> Path:
    """Execute world model training and return the final checkpoint path."""
    seed = int(cfg.seed)
    seed_everything(seed, deterministic=bool(cfg.deterministic))
    device = resolve_device(str(cfg.device))

    encoder = build_encoder(cfg, seed=seed).to(device)
    cache_path = cfg.data.get("cache_path", None)

    if cache_path is not None and Path(str(cache_path)).exists():
        episodes = load_cached_episodes(str(cache_path), fmt=str(cfg.data.cache_format))
        split = split_episodes_by_id(
            [ep.episode_id for ep in episodes],
            train_ratio=float(cfg.data.train_ratio),
            val_ratio=float(cfg.data.val_ratio),
            test_ratio=float(cfg.data.test_ratio),
            seed=seed,
        )
        ep_map = {ep.episode_id: ep for ep in episodes}
        train_eps = [ep_map[eid] for eid in split.train]
        val_eps = [ep_map[eid] for eid in split.val]
        import torch

        normalizer = EnvNormalizer.fit(
            env_name=str(cfg.data.env_name),
            actions=torch.cat([ep.actions for ep in train_eps], dim=0),
            proprio=torch.cat([ep.proprio for ep in train_eps], dim=0),
        )
        seq_len = int(cfg.data.seq_len)
        datasets = {
            "train": LatentSequenceDataset(train_eps, seq_len=seq_len, normalizer=normalizer),
            "val": LatentSequenceDataset(val_eps, seq_len=seq_len, normalizer=normalizer),
        }
    else:
        datasets, _split, normalizer, _ = build_synthetic_cached_dataset(
            num_episodes=int(cfg.data.num_episodes),
            episode_length=int(cfg.data.episode_length),
            seq_len=int(cfg.data.seq_len),
            image_size=int(cfg.data.image_size),
            action_dim=int(cfg.data.action_dim),
            proprio_dim=int(cfg.data.proprio_dim),
            env_name=str(cfg.data.env_name),
            seed=seed,
            encoder=encoder,
        )

    gen = make_generator(seed)
    train_loader = DataLoader(
        datasets["train"],
        batch_size=int(cfg.training.batch_size),
        shuffle=True,
        num_workers=int(cfg.training.num_workers),
        collate_fn=collate_latent_dataset,
        worker_init_fn=seed_worker,
        generator=gen,
    )
    val_loader = DataLoader(
        datasets["val"],
        batch_size=int(cfg.training.batch_size),
        shuffle=False,
        num_workers=int(cfg.training.num_workers),
        collate_fn=collate_latent_dataset,
    )

    model = build_dynamics_from_cfg(cfg)
    with ExperimentTracker(cfg) as tracker:
        normalizer.save(tracker.run_dir / "normalizer.json")
        trainer = DynamicsTrainer(
            model=model,
            cfg=cfg,
            device=device,
            normalizer=normalizer,
            tracker=tracker,
        )
        if cfg.training.get("resume_from", None):
            trainer.load_checkpoint(str(cfg.training.resume_from))
        ckpt_dir = tracker.run_dir / str(cfg.training.checkpoint_dir)
        metrics = trainer.fit(train_loader, val_loader=val_loader, checkpoint_dir=ckpt_dir)
        tracker.save_json("train_summary.json", metrics)
        ckpt_path = ckpt_dir / "last.pt"
        print(f"TRAIN_COMPLETE run_dir={tracker.run_dir} ckpt={ckpt_path}")
        return ckpt_path


@hydra.main(version_base=None, config_path=str(default_config_dir()), config_name="config")
def main(cfg: DictConfig) -> None:
    run_training(cfg)


if __name__ == "__main__":
    main()
