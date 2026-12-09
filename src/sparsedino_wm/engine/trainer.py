"""Training engine with AMP, cosine warmup LR, gradient clipping, EMA, and checkpoints."""

from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from sparsedino_wm.data.normalization import EnvNormalizer
from sparsedino_wm.data.schema import TrajectoryBatch
from sparsedino_wm.models.dynamics_vit import CausalDynamicsViT
from sparsedino_wm.models.losses import compute_dynamics_loss
from sparsedino_wm.utils.tracking import ExperimentTracker, get_git_sha


class EMAModel:
    """Maintains an exponential moving average copy of model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self._backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if not param.requires_grad or name not in self.shadow:
                continue
            self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> None:
        self._backup = {}
        for name, param in model.named_parameters():
            if name in self.shadow:
                self._backup[name] = param.detach().clone()
                param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if name in self._backup:
                param.copy_(self._backup[name])
        self._backup = {}

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "shadow": {k: v.cpu() for k, v in self.shadow.items()}}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = float(state["decay"])
        self.shadow = {k: v.clone() for k, v in state["shadow"].items()}


def build_dynamics_from_cfg(cfg: DictConfig | dict[str, Any]) -> CausalDynamicsViT:
    """Instantiate CausalDynamicsViT from Hydra config."""
    dyn = cfg.get("dynamics", cfg) if isinstance(cfg, dict) else getattr(cfg, "dynamics", cfg)
    enc = cfg.get("encoder", {}) if isinstance(cfg, dict) else getattr(cfg, "encoder", {})

    def _get(obj: Any, key: str, default: Any) -> Any:
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    return CausalDynamicsViT(
        embed_dim=int(_get(dyn, "embed_dim", _get(enc, "embed_dim", 384))),
        depth=int(_get(dyn, "depth", 4)),
        num_heads=int(_get(dyn, "num_heads", 6)),
        mlp_ratio=float(_get(dyn, "mlp_ratio", 4.0)),
        dropout=float(_get(dyn, "dropout", 0.0)),
        max_history=int(_get(dyn, "max_history", 16)),
        action_dim=int(_get(dyn, "action_dim", 2)),
        proprio_dim=int(_get(dyn, "proprio_dim", 4)),
        num_patches=int(_get(dyn, "num_patches", _get(enc, "num_patches", 256))),
        use_proprio=bool(_get(dyn, "use_proprio", True)),
        proprio_dropout=float(_get(dyn, "proprio_dropout", 0.0)),
        predict_proprio=bool(_get(dyn, "predict_proprio", True)),
    )


class DynamicsTrainer:
    """Resumable trainer for CausalDynamicsViT with AMP, cosine warmup, EMA, and logging."""

    def __init__(
        self,
        model: CausalDynamicsViT,
        cfg: DictConfig | dict[str, Any],
        device: torch.device,
        normalizer: EnvNormalizer | None = None,
        tracker: ExperimentTracker | None = None,
    ) -> None:
        self.model = model.to(device)
        self.cfg = cfg if isinstance(cfg, DictConfig) else OmegaConf.create(cfg)
        self.device = device
        self.normalizer = normalizer
        self.tracker = tracker

        tcfg = self.cfg.training
        self.epochs = int(tcfg.epochs)
        self.lr = float(tcfg.lr)
        self.min_lr = float(OmegaConf.select(self.cfg, "training.min_lr", default=1e-5))
        self.warmup_steps = int(tcfg.warmup_steps)
        self.grad_clip = float(tcfg.grad_clip)
        self.rollout_horizon = int(tcfg.rollout_horizon)
        self.rollout_loss_weight = float(tcfg.rollout_loss_weight)

        self.use_amp = bool(tcfg.amp) and device.type == "cuda"
        amp_dtype_name = str(OmegaConf.select(self.cfg, "training.amp_dtype", default="bf16"))
        self.amp_dtype = torch.bfloat16 if amp_dtype_name == "bf16" else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp and self.amp_dtype == torch.float16)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=float(tcfg.weight_decay),
        )
        self.ema = EMAModel(self.model, decay=float(tcfg.ema_decay))
        self.global_step = 0
        self.current_epoch = 0

    def _compute_lr(self, step: int, total_steps: int) -> float:
        if total_steps <= 0:
            return self.lr
        if step < self.warmup_steps and self.warmup_steps > 0:
            return self.lr * float(step + 1) / float(self.warmup_steps)
        progress = min(1.0, max(0.0, (step - self.warmup_steps) / max(1, total_steps - self.warmup_steps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.lr - self.min_lr) * cosine

    def _set_lr(self, lr_val: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr_val

    def train_step(self, batch: TrajectoryBatch, total_steps: int) -> dict[str, float]:
        self.model.train()
        batch = batch.to(self.device)
        if batch.patch_tokens is None:
            raise ValueError("TrajectoryBatch must include cached patch_tokens for dynamics training.")

        lr_val = self._compute_lr(self.global_step, total_steps)
        self._set_lr(lr_val)
        self.optimizer.zero_grad(set_to_none=True)

        amp_ctx: Any = (
            torch.amp.autocast("cuda", dtype=self.amp_dtype)
            if self.use_amp
            else nullcontext()
        )
        with amp_ctx:
            loss_info = compute_dynamics_loss(
                model=self.model,
                patch_tokens=batch.patch_tokens,
                actions=batch.actions,
                proprio=batch.proprio,
                rollout_horizon=self.rollout_horizon,
                rollout_loss_weight=self.rollout_loss_weight,
            )

        if self.scaler.is_enabled():
            self.scaler.scale(loss_info.total_loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss_info.total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

        self.ema.update(self.model)
        self.global_step += 1

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 * 1024.0)
            if self.device.type == "cuda"
            else 0.0
        )

        return {
            "loss": float(loss_info.total_loss.detach().item()),
            "step1_mse": loss_info.step1_latent_mse,
            "rollout_mse": loss_info.rollout_latent_mse,
            "proprio_mse": loss_info.proprio_mse,
            "cosine_sim": loss_info.cosine_sim,
            "lr": lr_val,
            "peak_vram_mb": peak_vram_mb,
        }

    @torch.no_grad()
    def evaluate(self, val_loader: DataLoader[Any], use_ema: bool = True) -> dict[str, float]:
        self.model.eval()
        if use_ema:
            self.ema.apply_to(self.model)

        totals = {"val_loss": 0.0, "val_step1_mse": 0.0, "val_rollout_mse": 0.0, "val_cosine_sim": 0.0}
        count = 0
        try:
            for batch in val_loader:
                b = batch.to(self.device)
                if b.patch_tokens is None:
                    continue
                info = compute_dynamics_loss(
                    model=self.model,
                    patch_tokens=b.patch_tokens,
                    actions=b.actions,
                    proprio=b.proprio,
                    rollout_horizon=self.rollout_horizon,
                    rollout_loss_weight=self.rollout_loss_weight,
                )
                totals["val_loss"] += float(info.total_loss.item())
                totals["val_step1_mse"] += info.step1_latent_mse
                totals["val_rollout_mse"] += info.rollout_latent_mse
                totals["val_cosine_sim"] += info.cosine_sim
                count += 1
        finally:
            if use_ema:
                self.ema.restore(self.model)

        denom = max(1, count)
        return {k: v / denom for k, v in totals.items()}

    def fit(
        self,
        train_loader: DataLoader[Any],
        val_loader: DataLoader[Any] | None = None,
        checkpoint_dir: str | Path | None = None,
    ) -> dict[str, float]:
        total_steps = self.epochs * max(1, len(train_loader))
        ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else (
            self.tracker.run_dir / "checkpoints" if self.tracker is not None else Path("checkpoints")
        )
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        best_val = float("inf")
        last_metrics: dict[str, float] = {}

        for epoch in range(self.current_epoch, self.epochs):
            self.current_epoch = epoch
            epoch_loss = 0.0
            n_batches = 0
            for batch in train_loader:
                metrics = self.train_step(batch, total_steps=total_steps)
                epoch_loss += metrics["loss"]
                n_batches += 1
                last_metrics = metrics
                if self.tracker is not None:
                    self.tracker.log_metrics(metrics, step=self.global_step, split="train")

            summary: dict[str, float] = {"epoch": float(epoch + 1), "train_epoch_loss": epoch_loss / max(1, n_batches)}
            if val_loader is not None:
                val_metrics = self.evaluate(val_loader, use_ema=True)
                summary.update(val_metrics)
                if val_metrics["val_loss"] < best_val:
                    best_val = val_metrics["val_loss"]
                    self.save_checkpoint(ckpt_dir / "best.pt")

            if self.tracker is not None:
                self.tracker.log_metrics(summary, step=self.global_step, split="eval")
            self.save_checkpoint(ckpt_dir / "last.pt")
            last_metrics.update(summary)

        return last_metrics

    def save_checkpoint(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "git_sha": get_git_sha(),
            "config": OmegaConf.to_container(self.cfg, resolve=True),
            "model_state_dict": self.model.state_dict(),
            "ema_state_dict": self.ema.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "normalizer": self.normalizer.to_dict() if self.normalizer is not None else None,
        }
        torch.save(payload, target)
        return target

    def load_checkpoint(self, path: str | Path, apply_ema: bool = False) -> dict[str, Any]:
        ckpt: dict[str, Any] = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if "ema_state_dict" in ckpt:
            self.ema.load_state_dict(ckpt["ema_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.current_epoch = int(ckpt.get("epoch", 0))
        self.global_step = int(ckpt.get("global_step", 0))
        if ckpt.get("normalizer") is not None:
            self.normalizer = EnvNormalizer.from_dict(ckpt["normalizer"])
        if apply_ema:
            self.ema.apply_to(self.model)
        return ckpt
