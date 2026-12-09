# SparseDINO-WM

**Action-Conditioned Latent World Model & Receding-Horizon MPC Planner with 40% Spatial Patch-Token Pruning**

SparseDINO-WM operates directly in frozen **DINOv2 (ViT-S/14)** spatial patch-token space without a pixel decoder. A strictly causal spatiotemporal ViT dynamics predictor models forward environment transitions over `(z_t, a_t, p_t)`, while **40% in-loop spatial patch-token pruning (`256 → 154` tokens)** accelerates receding-horizon **CEM / MPPI** trajectory optimization while preserving 2D spatial positional identity.

---

## Key Features

- **Zero-Decoder Frozen DINOv2 Representation**: Extracts `256` (`16×16`) spatial patch tokens + `1` CLS token (`D = 384`) from `224×224` RGB frames with strict parameter locking (`requires_grad=False`, permanent `.eval()`), paired with `MockDINOv2Encoder` for fast CPU verification on Windows.
- **Leakage-Free Offline Video-Action Pipeline**: Episode-ID-based 80/10/10 splits ([`split_episodes_by_id`](src/sparsedino_wm/data/splits.py)), HDF5/NPZ sequence caching aligned at `(z_t, a_t) -> z_{t+1}` ([`feature_cache.py`](src/sparsedino_wm/data/feature_cache.py)), and JSON-serialized per-environment action/proprioception normalization ([`EnvNormalizer`](src/sparsedino_wm/data/normalization.py)).
- **Strictly Causal Spatiotemporal Dynamics ViT**: Block-causal attention across timesteps predicting next-step patch tokens and proprioception ([`CausalDynamicsViT`](src/sparsedino_wm/models/dynamics_vit.py)), trained with 1-step + multi-step autoregressive rollout MSE, AMP (`bf16`/`fp16`), cosine warmup LR, gradient clipping, and EMA checkpoints ([`DynamicsTrainer`](src/sparsedino_wm/engine/trainer.py)).
- **40% Spatial Patch-Token Pruning**: [`PatchPruner`](src/sparsedino_wm/models/pruning.py) supports `dense` (`256` tokens), `spatial_prune(ratio=0.40)` (`154` tokens via attention-norm, motion-salience, goal-relevance, or hybrid scoring while preserving exact original 2D spatial embeddings), and `cls_only` (`1` token) baselines inside [`LatentRolloutEngine`](src/sparsedino_wm/models/rollout.py).
- **Receding-Horizon MPC (CEM & MPPI)**: Batched [`CEMPlanner`](src/sparsedino_wm/planning/cem.py) and [`MPPIPlanner`](src/sparsedino_wm/planning/mppi.py) orchestrated by [`MPCController`](src/sparsedino_wm/planning/mpc_controller.py) with warm-start shifting across [`PushTEnvWrapper`](src/sparsedino_wm/eval/envs.py), [`PointMazeEnvWrapper`](src/sparsedino_wm/eval/envs.py), and [`Mock2DKinematicEnv`](src/sparsedino_wm/eval/envs.py).
- **Automated Rollout-Drift & Failure Taxonomy Diagnostics**: Horizon sweeps ($H \in \{1..24\}$) flagging $H > 12$ latent cosine decay ([`drift_analysis.py`](src/sparsedino_wm/eval/drift_analysis.py)), automated episode failure tagging (`contact_slip`, `proprioception_sensitivity`, `latent_drift_divergence`, `oscillation_or_timeout` + failed-episode video export) ([`failure_taxonomy.py`](src/sparsedino_wm/eval/failure_taxonomy.py)), warmup-adjusted p50/p95 latency + peak VRAM profiling ([`profiler.py`](src/sparsedino_wm/eval/profiler.py)), resumable Hydra ablations, and Markdown/CSV reporting.

---

## Architecture Pipeline

```text
  RGB Frames [B, T, 3, 224, 224]
         │
         ▼  Frozen DINOv2 ViT-S/14 (or MockDINOv2Encoder) — no pixel decoder
  Patch Tokens z_t [B, T, 256, 384]  +  CLS [B, T, 384]
         │
         ├──► Training: CausalDynamicsViT (block-causal mask) ──► 1-step + rollout MSE
         │
         └──► MPC Planning Loop:
                 PatchPruner (dense: 256 | spatial_prune 40%: 154 | cls_only: 1)
                    │  (preserves exact original 2D spatial positional indices)
                    ▼
                 LatentRolloutEngine ──► CEM / MPPI Optimizer ──► First k Unnormalized Actions
```

---

## Benchmark Targets (DINO-WM vs. SparseDINO-WM)

| Model | Environment | Tokens | Success Rate | CEM Latency Reduction |
| :--- | :--- | ---: | ---: | ---: |
| DINO-WM (Dense Baseline) | PushT | 256 | 75.0% | — |
| SparseDINO-WM (Reproduced Dense) | PushT | 256 | 73.3% | 0.0% |
| **SparseDINO-WM (40% Spatial Prune)** | PushT | **154** | **70.0%** | **-41.0%** |
| CLS-Only Pooling Baseline | PushT | 1 | 43.3% | -78.0% |
| SparseDINO-WM (Dense) | PointMaze | 256 | 96.7% | — |

---

## Repository Structure

```text
sparsedino-wm/
├── configs/
│   ├── config.yaml                  # Root Hydra configuration
│   ├── encoder/                     # mock_dino.yaml, dinov2_vits14.yaml
│   ├── dynamics/                    # causal_vit.yaml
│   ├── data/                        # synthetic.yaml, pusht_pointmaze.yaml
│   ├── planner/                     # cem.yaml, mppi.yaml
│   ├── eval/                        # default.yaml
│   └── ablation/                    # matrix.yaml + standalone ablation presets
├── src/sparsedino_wm/
│   ├── utils/                       # seeding.py, tracking.py, config.py
│   ├── data/                        # schema.py, splits.py, normalization.py, feature_cache.py
│   ├── models/                      # encoder.py, conditioning.py, dynamics_vit.py, losses.py, pruning.py, rollout.py
│   ├── engine/                      # trainer.py (AMP, cosine warmup, EMA, checkpoints)
│   ├── planning/                    # costs.py, cem.py, mppi.py, mpc_controller.py
│   └── eval/                        # envs.py, drift_analysis.py, failure_taxonomy.py, profiler.py
├── scripts/
│   ├── train_wm.py                  # Hydra training entrypoint
│   ├── evaluate_mpc.py              # Closed-loop MPC evaluation -> eval_summary.json
│   ├── run_ablations.py             # Resumable ablation sweep + --dry-run validator
│   ├── generate_report.py           # Aggregates logs -> report.md & summary.csv
│   └── setup_gpu.sh                 # Cloud GPU environment bootstrap (EGL/MuJoCo)
├── notebooks/
│   └── run_sparsedino_gpu.ipynb     # Colab L4/A100, RunPod, Kaggle notebook
├── tests/
│   ├── test_phase1_infra.py         # Seeding determinism, Hydra overrides, JSONL tracking
│   ├── test_phase2_data.py          # Zero episode leakage, param lock, normalizer, cache alignment
│   ├── test_phase3_dynamics.py      # Causality (0.0 diff/grad), 1-batch overfit, ckpt reload, smoke run
│   ├── test_phase4_pruning.py       # 256 -> 154 -> 1 counts, spatial index preservation, CPU speedup
│   ├── test_phase5_mpc.py           # CEM/MPPI convergence, mode toggles, closed-loop eval
│   └── test_phase6_diagnostics.py   # Ablation dry-run, drift/failure/latency JSON, Markdown/CSV report
├── Dockerfile
├── Makefile
└── pyproject.toml
```

---

## Quickstart & Local Verification (Windows PowerShell)

All 6 verification suites run locally on Windows CPU in under 2 minutes using `MockDINOv2Encoder`, deterministic synthetic trajectories, and `Mock2DKinematicEnv`:

```powershell
# 1. Create virtual environment & install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 2. Lint, static type check, and full 6-phase test suite
python -m ruff check src tests scripts
python -m mypy src
python -m pytest -v

# 3. Smoke runs & diagnostic reports
python -m sparsedino_wm.cli dynamics.depth=6 planner.cem_samples=256
python scripts/train_wm.py encoder=mock_dino training.epochs=2
python scripts/run_ablations.py --dry-run
python scripts/generate_report.py
```

---

## Cloud GPU Execution (Colab L4/A100, RunPod, Kaggle)

Switch from local CPU mock verification to real DINOv2 ViT-S/14 & PushT/PointMaze datasets via Hydra overrides:

```bash
# 1. Install GPU + robotics dependencies and configure headless MuJoCo EGL
bash scripts/setup_gpu.sh

# 2. Train causal dynamics ViT on cached DINOv2 ViT-S/14 patch tokens
python3 scripts/train_wm.py encoder=dinov2_vits14 data=pusht_pointmaze training.amp=true training.epochs=50

# 3. Run closed-loop CEM MPC with 40% spatial patch pruning
python3 scripts/evaluate_mpc.py \
  encoder=dinov2_vits14 \
  eval.env_name=pusht \
  planner=cem \
  planner.pruning_mode=spatial_prune \
  planner.pruning_ratio=0.40 \
  eval.num_episodes=30 \
  eval.record_video=true

# 4. Run full controlled ablation matrix and generate Markdown/CSV report
python3 scripts/run_ablations.py
python3 scripts/generate_report.py
```

Or launch [`notebooks/run_sparsedino_gpu.ipynb`](notebooks/run_sparsedino_gpu.ipynb) directly on Colab / Kaggle / RunPod.

---

## Verification Matrix

| Gate | Assertion | Command |
| :--- | :--- | :--- |
| **Determinism & Configs** | Bitwise-identical seeded tensors; Hydra overrides dump `config_resolved.yaml` | `pytest tests/test_phase1_infra.py` |
| **Data & Param Lock** | Zero train/val/test episode overlap; DINOv2 `requires_grad=False`; `1e-5` normalizer round-trip | `pytest tests/test_phase2_data.py` |
| **Causality & Overfit** | `0.0` future diff & gradient; >90% 1-batch MSE drop; EMA checkpoint reload match | `pytest tests/test_phase3_dynamics.py` |
| **Token Pruning** | Exact `256 → 154 → 1` counts; preserved 2D spatial embeddings; CPU rollout speedup | `pytest tests/test_phase4_pruning.py` |
| **MPC Planners** | Monotonic CEM/MPPI cost reduction; closed-loop `eval_summary.json`; mode toggles | `pytest tests/test_phase5_mpc.py` |
| **Diagnostics & Ablations** | All Hydra presets validate (`--dry-run`); `drift_curve.json`, `failure_taxonomy.json`, `latency_profile.json`, Markdown/CSV | `pytest tests/test_phase6_diagnostics.py` |
