#!/usr/bin/env bash
set -e

echo "=============================="
echo "  KIVE Setup"
echo "=============================="

# 1. Install pip requirements
echo "[1/4] Installing pip requirements..."
pip install -q -r requirements.txt

# 2. W&B login
echo "[2/4] Configuring W&B..."
if [ -n "$WANDB_API_KEY" ]; then
    wandb login "$WANDB_API_KEY" 2>/dev/null && echo "  W&B logged in." || echo "  W&B login failed (non-fatal)."
else
    echo "  WANDB_API_KEY not set — skipping W&B login."
fi

# 3. Create directories
echo "[3/4] Creating directories..."
mkdir -p data logs models

# 4. Startup checklist
echo "[4/4] Environment checklist:"
echo "=============================="

check_var() {
    if [ -n "${!1}" ]; then
        echo "  ✓ $1 is set"
    else
        echo "  ✗ $1 is MISSING"
    fi
}

check_var ANTHROPIC_API_KEY
check_var WANDB_API_KEY
check_var WANDB_PROJECT
check_var HF_TOKEN

echo ""
echo "  Directories:"
for d in data logs models; do
    [ -d "$d" ] && echo "    ✓ $d/" || echo "    ✗ $d/ missing"
done

echo ""
echo "Setup complete. Run: python run_pipeline.py --generate --score --train-rl --evaluate"
echo "=============================="
