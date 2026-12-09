"""Phase 3 Verification Gate: strict causality, 1-batch CPU overfit, ckpt reload, 2-epoch smoke."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir

from sparsedino_wm.data.feature_cache import build_synthetic_cached_dataset, collate_latent_dataset
from sparsedino_wm.engine.trainer import DynamicsTrainer
from sparsedino_wm.models.dynamics_vit import CausalDynamicsViT
from sparsedino_wm.utils.seeding import seed_everything

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"


def test_strict_temporal_causality_value_and_gradient() -> None:
    """Perturbing z_{t+1}, a_{t+1}, or p_{t+1} produces exact 0.0 diff & grad on outputs <= t."""
    seed_everything(42)
    model = CausalDynamicsViT(
        embed_dim=64,
        depth=2,
        num_heads=4,
        max_history=8,
        action_dim=2,
        proprio_dim=4,
        num_patches=16,
    )
    model.eval()

    bsz, seq_len, n_p, dim = 2, 5, 16, 64
    z = torch.randn(bsz, seq_len, n_p, dim, requires_grad=True)
    a = torch.randn(bsz, seq_len, 2, requires_grad=True)
    p = torch.randn(bsz, seq_len, 4, requires_grad=True)

    out_base = model(z, a, p)

    # 1) Value invariance check: perturb all timesteps >= t_split (t_split = 3)
    t_split = 3
    z_pert = z.detach().clone()
    a_pert = a.detach().clone()
    p_pert = p.detach().clone()
    z_pert[:, t_split:] += 10.0
    a_pert[:, t_split:] -= 7.5
    p_pert[:, t_split:] += 3.25

    out_pert = model(z_pert, a_pert, p_pert)
    diff_patches = (out_base.pred_patches[:, :t_split] - out_pert.pred_patches[:, :t_split]).abs().max()
    assert float(diff_patches.item()) == 0.0
    assert out_base.pred_proprio is not None and out_pert.pred_proprio is not None
    diff_proprio = (out_base.pred_proprio[:, :t_split] - out_pert.pred_proprio[:, :t_split]).abs().max()
    assert float(diff_proprio.item()) == 0.0

    # 2) Gradient causality check: scalar loss only on outputs[:, :t_split] -> zero grad at >= t_split
    loss_early = out_base.pred_patches[:, :t_split].sum() + out_base.pred_proprio[:, :t_split].sum()
    loss_early.backward()
    assert z.grad is not None and a.grad is not None and p.grad is not None
    assert float(z.grad[:, t_split:].abs().max().item()) == 0.0
    assert float(a.grad[:, t_split:].abs().max().item()) == 0.0
    assert float(p.grad[:, t_split:].abs().max().item()) == 0.0


def test_single_batch_cpu_overfit() -> None:
    """Training CausalDynamicsViT on a single synthetic batch for 80 steps drops MSE by >90%."""
    seed_everything(42)
    datasets, _, _, _ = build_synthetic_cached_dataset(
        num_episodes=4,
        episode_length=8,
        seq_len=4,
        image_size=112,
        seed=42,
    )
    batch = collate_latent_dataset([datasets["train"][0], datasets["train"][1]])
    assert batch.patch_tokens is not None

    model = CausalDynamicsViT(
        embed_dim=384,
        depth=2,
        num_heads=6,
        max_history=8,
        action_dim=2,
        proprio_dim=4,
        num_patches=64,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)

    z = batch.patch_tokens
    a = batch.actions
    p = batch.proprio

    model.train()
    with torch.no_grad():
        init_pred = model(z[:, :-1], a[:, :-1], p[:, :-1]).pred_patches
        init_mse = float(F.mse_loss(init_pred, z[:, 1:]).item())

    final_mse = init_mse
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        pred = model(z[:, :-1], a[:, :-1], p[:, :-1]).pred_patches
        loss = F.mse_loss(pred, z[:, 1:])
        loss.backward()
        opt.step()
        final_mse = float(loss.item())

    assert final_mse < 0.1 * init_mse, f"Expected >90% MSE drop: init={init_mse:.6f}, final={final_mse:.6f}"


def test_checkpoint_save_and_reload_identical_rollouts(tmp_path: Path) -> None:
    """Reloaded checkpoint + EMA weights produce identical multi-step rollouts within 1e-5."""
    seed_everything(42)
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(
            config_name="config",
            overrides=[
                "dynamics.depth=2",
                "dynamics.num_patches=64",
                "training.epochs=1",
                f'output_dir="{tmp_path.as_posix()}"',
            ],
        )

    datasets, _, normalizer, _ = build_synthetic_cached_dataset(
        num_episodes=4,
        episode_length=8,
        seq_len=4,
        image_size=112,
        seed=42,
    )
    batch = collate_latent_dataset([datasets["train"][0]])
    assert batch.patch_tokens is not None

    model1 = CausalDynamicsViT(
        embed_dim=384,
        depth=2,
        num_heads=6,
        max_history=8,
        action_dim=2,
        proprio_dim=4,
        num_patches=64,
    )
    trainer1 = DynamicsTrainer(model1, cfg, device=torch.device("cpu"), normalizer=normalizer)
    trainer1.train_step(batch, total_steps=10)
    ckpt_path = trainer1.save_checkpoint(tmp_path / "ckpt.pt")

    trainer1.ema.apply_to(model1)
    model1.eval()
    with torch.no_grad():
        out1 = model1(batch.patch_tokens[:, :-1], batch.actions[:, :-1], batch.proprio[:, :-1])

    model2 = CausalDynamicsViT(
        embed_dim=384,
        depth=2,
        num_heads=6,
        max_history=8,
        action_dim=2,
        proprio_dim=4,
        num_patches=64,
    )
    trainer2 = DynamicsTrainer(model2, cfg, device=torch.device("cpu"))
    trainer2.load_checkpoint(ckpt_path, apply_ema=True)
    model2.eval()
    with torch.no_grad():
        out2 = model2(batch.patch_tokens[:, :-1], batch.actions[:, :-1], batch.proprio[:, :-1])

    assert trainer2.normalizer is not None
    assert trainer2.normalizer.env_name == normalizer.env_name
    assert torch.allclose(out1.pred_patches, out2.pred_patches, atol=1e-5, rtol=1e-5)


def test_two_epoch_cpu_smoke_training_script(tmp_path: Path) -> None:
    """End-to-end 2-epoch CPU smoke training writes JSONL logs and valid .pt checkpoint."""
    cmd = [
        sys.executable,
        "scripts/train_wm.py",
        "encoder=mock_dino",
        "training.epochs=2",
        "training.batch_size=4",
        "data.num_episodes=6",
        "data.episode_length=8",
        "data.seq_len=4",
        "dynamics.depth=2",
        f'output_dir="{tmp_path.as_posix()}"',
        "run_id=smoke_phase3",
        f'hydra.run.dir="{(tmp_path / "hydra").as_posix()}"',
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, check=True)
    assert "TRAIN_COMPLETE" in proc.stdout

    run_dir = tmp_path / "smoke_phase3"
    metrics_file = run_dir / "metrics.jsonl"
    ckpt_file = run_dir / "checkpoints" / "last.pt"
    norm_file = run_dir / "normalizer.json"

    assert metrics_file.exists()
    assert ckpt_file.exists()
    assert norm_file.exists()

    records = [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines()]
    assert any(r["split"] == "train" for r in records)
    assert any(r["split"] == "eval" for r in records)
