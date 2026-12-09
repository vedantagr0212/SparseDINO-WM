#!/usr/bin/env bash
set -euo pipefail

echo "[SparseDINO-WM] Setting up Linux Cloud GPU environment (Colab/RunPod/Kaggle)..."

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

python3 -m pip install --upgrade pip
pip install -e ".[dev,gpu]"

python3 - <<'EOF'
import torch
print("PyTorch:", torch.__version__, "CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
EOF

echo "[SparseDINO-WM] Validating ablation matrix..."
python3 scripts/run_ablations.py --dry-run

echo "[SparseDINO-WM] Setup complete. Example GPU commands:"
echo "  python3 scripts/train_wm.py encoder=dinov2_vits14 data=pusht_pointmaze training.amp=true training.epochs=50"
echo "  python3 scripts/evaluate_mpc.py encoder=dinov2_vits14 eval.env_name=pusht planner=cem planner.pruning_mode=spatial_prune planner.pruning_ratio=0.40"
echo "  python3 scripts/run_ablations.py"
echo "  python3 scripts/generate_report.py"
