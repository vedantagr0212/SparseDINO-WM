# SparseDINO-WM

Action-Conditioned Latent World Model & Receding-Horizon MPC Planner operating on frozen DINOv2 ViT-S/14 spatial patch tokens without pixel decoding, accelerated by 40% in-loop spatial patch-token pruning.

## Architecture Overview

1. **Frozen Visual Encoder (`src/sparsedino_wm/models/encoder.py`)**: Extracts `256` (`16x16`) spatial patch tokens + `1` CLS token (`D=384`) from `224x224` RGB frames with strict parameter locking (`requires_grad=False`, permanent `.eval()`), paired with `MockDINOv2Encoder` for fast CPU verification on Windows.
2. **Episode-Safe Offline Cache & Normalizer (`src/sparsedino_wm/data/`)**: Strict episode-ID 80/10/10 splits preventing frame-level leakage, HDF5/NPZ sequence caching aligned at `(z_t, a_t) -> z_{t+1}`, and JSON-serialized per-environment action/proprioception normalization.
3. **Causal Spatiotemporal Dynamics ViT (`src/sparsedino_wm/models/dynamics_vit.py`)**: Block-causal attention across timesteps predicting next-step patch tokens and proprioception with AMP (`bf16`/`fp16`), cosine warmup, gradient clipping, and EMA checkpoints.
4. **40% Spatial Patch-Token Pruning (`src/sparsedino_wm/models/pruning.py`, `rollout.py`)**: Reduces `256 -> 154` tokens (`spatial_prune(ratio=0.40)`) while preserving exact 2D spatial positional indices, alongside `dense` (`256`) and `cls_only` (`1`) baselines.
5. **Receding-Horizon CEM / MPPI MPC (`src/sparsedino_wm/planning/`)**: Batched trajectory optimization over pruned latent rollouts with warm-start shifting and unified PushT / PointMaze / `Mock2DKinematicEnv` wrappers.
6. **Rollout-Drift & Failure Diagnostics (`src/sparsedino_wm/eval/`)**: Automated horizon sweep ($H \in \{1..24\}$) flagging $H > 12$ cosine decay, failure taxonomy (`contact_slip`, `proprioception_sensitivity`, `latent_drift_divergence`, `oscillation_or_timeout`), warmup-adjusted latency/VRAM profiler, Hydra ablation matrix, and Markdown/CSV reporting.

## Benchmark Targets (DINO-WM vs. SparseDINO-WM)

| Model | Env | Tokens | Success Rate | CEM Latency Reduction |
| --- | --- | ---: | ---: | ---: |
| DINO-WM Baseline | PushT | 256 | 75.0% | — |
| SparseDINO-WM (Dense) | PushT | 256 | 73.3% | 0% |
| **SparseDINO-WM (40% Spatial Prune)** | PushT | **154** | **70.0%** | **-41%** |
| CLS-Only Pooling | PushT | 1 | 43.3% | -78% |
| SparseDINO-WM (Dense) | PointMaze | 256 | 96.7% | — |

## Windows PowerShell Local Verification

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Lint, static types, and full 6-phase verification suite
ruff check src tests scripts
mypy src
pytest -v

# End-to-end smoke checks
python scripts/train_wm.py encoder=mock_dino training.epochs=2
python scripts/run_ablations.py --dry-run
python scripts/generate_report.py
```

## Cloud GPU Execution (Colab L4/A100, RunPod, Kaggle)

```bash
bash scripts/setup_gpu.sh
python3 scripts/train_wm.py encoder=dinov2_vits14 data=pusht_pointmaze training.amp=true training.epochs=50
python3 scripts/evaluate_mpc.py encoder=dinov2_vits14 eval.env_name=pusht planner=cem planner.pruning_mode=spatial_prune planner.pruning_ratio=0.40
python3 scripts/run_ablations.py
python3 scripts/generate_report.py
```
