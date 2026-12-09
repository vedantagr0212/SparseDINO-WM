"""Phase 2 Verification Gate: episode splits, frozen DINOv2 param lock, normalization, cache alignment."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from sparsedino_wm.data.feature_cache import (
    LatentSequenceDataset,
    build_synthetic_cached_dataset,
    generate_synthetic_episodes,
    load_cached_episodes,
    save_cached_episodes,
)
from sparsedino_wm.data.normalization import EnvNormalizer
from sparsedino_wm.data.splits import split_episodes_by_id
from sparsedino_wm.models.encoder import FrozenDINOv2Encoder, MockDINOv2Encoder


def test_episode_split_zero_leakage() -> None:
    """Train, val, and test episode IDs must be strictly disjoint."""
    pusht_ids = [f"pusht_ep_{i:04d}" for i in range(50)]
    split = split_episodes_by_id(pusht_ids, 0.8, 0.1, 0.1, seed=42)

    train_set = set(split.train)
    val_set = set(split.val)
    test_set = set(split.test)

    assert train_set & val_set == set()
    assert train_set & test_set == set()
    assert val_set & test_set == set()
    assert len(train_set) + len(val_set) + len(test_set) == 50


def test_frozen_encoder_param_lock_and_shapes() -> None:
    """Every encoder parameter must stay requires_grad=False and .eval() across forward passes."""
    mock_enc = MockDINOv2Encoder(embed_dim=384, patch_size=14, image_size=224, seed=42)
    mock_enc.train(True)
    assert not mock_enc.training
    for name, param in mock_enc.named_parameters():
        assert param.requires_grad is False, f"Parameter {name} unexpectedly trainable"

    frames = torch.rand(2, 3, 3, 224, 224)
    out = mock_enc(frames)
    assert out.patch_tokens.shape == (2, 3, 256, 384)
    assert out.cls_tokens.shape == (2, 3, 384)
    assert not mock_enc.training

    # Also verify FrozenDINOv2Encoder wrapper locks an injected backbone
    class _DummyDINO(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(3, 384)

        def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            bsz = x.shape[0]
            mean_rgb = x.mean(dim=(-2, -1))
            cls_tok = self.proj(mean_rgb)
            patches = cls_tok.unsqueeze(1).expand(bsz, 256, 384).clone()
            return {"x_norm_patchtokens": patches, "x_norm_clstoken": cls_tok}

    frozen_wrapper = FrozenDINOv2Encoder(backbone=_DummyDINO())
    frozen_wrapper.train(True)
    assert not frozen_wrapper.training
    for name, param in frozen_wrapper.named_parameters():
        assert param.requires_grad is False, f"Parameter {name} unexpectedly trainable"
    w_out = frozen_wrapper(frames[:, 0])
    assert w_out.patch_tokens.shape == (2, 256, 384)
    assert w_out.cls_tokens.shape == (2, 384)


def test_normalization_roundtrip_and_json(tmp_path: Path) -> None:
    """unnormalize(normalize(x)) matches original actions and proprio within 1e-5."""
    torch.manual_seed(42)
    actions = torch.randn(32, 8, 2) * 3.5 + 1.25
    proprio = torch.randn(32, 8, 4) * 0.8 - 0.5

    for mode in ("zscore", "minmax"):
        norm = EnvNormalizer.fit("pusht", actions, proprio, mode=mode)
        norm_path = tmp_path / f"norm_{mode}.json"
        norm.save(norm_path)
        reloaded = EnvNormalizer.load(norm_path)

        act_rt = reloaded.unnormalize_actions(reloaded.normalize_actions(actions))
        pro_rt = reloaded.unnormalize_proprio(reloaded.normalize_proprio(proprio))
        assert torch.allclose(act_rt, actions, atol=1e-5, rtol=1e-5)
        assert torch.allclose(pro_rt, proprio, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("fmt", ["hdf5", "npz"])
def test_feature_cache_roundtrip_and_timestamp_alignment(tmp_path: Path, fmt: str) -> None:
    """Cached slices preserve exact (z_t, a_t) -> z_{t+1} alignment without off-by-one shifts."""
    enc = MockDINOv2Encoder(seed=42)
    episodes = generate_synthetic_episodes(
        num_episodes=6,
        episode_length=10,
        seed=42,
        encoder=enc,
        include_frames=False,
    )
    ext = "h5" if fmt == "hdf5" else "npz"
    cache_path = tmp_path / f"cache.{ext}"
    save_cached_episodes(episodes, cache_path, fmt=fmt)

    split = split_episodes_by_id([ep.episode_id for ep in episodes], seed=42)
    loaded_train = load_cached_episodes(cache_path, episode_ids=split.train, fmt=fmt)
    assert {ep.episode_id for ep in loaded_train} == set(split.train)

    ds = LatentSequenceDataset(loaded_train, seq_len=5)
    sample = ds[1]
    assert sample.timesteps is not None
    # Contiguous unit-incrementing timestamps: t_0, t_0+1, ..., t_0+4
    diffs = sample.timesteps[1:] - sample.timesteps[:-1]
    assert torch.equal(diffs, torch.ones_like(diffs))

    # Verify exact match against source episode tokens at the same timesteps
    source_ep = next(ep for ep in episodes if ep.episode_id == sample.episode_id)
    assert source_ep.patch_tokens is not None and sample.patch_tokens is not None
    t0 = int(sample.timesteps[0].item())
    assert torch.allclose(sample.patch_tokens[:-1], source_ep.patch_tokens[t0 : t0 + 4])
    assert torch.allclose(sample.patch_tokens[1:], source_ep.patch_tokens[t0 + 1 : t0 + 5])
    assert torch.allclose(sample.actions[:-1], source_ep.actions[t0 : t0 + 4])


def test_build_synthetic_cached_dataset_splits() -> None:
    """End-to-end synthetic dataset builder yields disjoint splits and normalized slices."""
    datasets, split, normalizer, _ = build_synthetic_cached_dataset(
        num_episodes=10,
        episode_length=12,
        seq_len=6,
        seed=42,
    )
    split.assert_disjoint()
    assert len(datasets["train"]) > 0
    assert len(datasets["val"]) > 0
    assert len(datasets["test"]) > 0
    assert normalizer.env_name == "mock_2d"
