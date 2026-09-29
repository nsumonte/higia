#!/bin/bash
# ================================================================
#  EUNACOM Eval — Environment setup for Brev.dev (8x A100 80GB)
#
#  Creates an isolated Python venv at ~/eunacom_eval/.venv and installs
#  all dependencies inside it. The eval scripts auto-activate the venv,
#  so you only need to run this ONCE per fresh Brev instance.
# ================================================================
set -e

echo "================================================================"
echo "  EUNACOM Eval — Brev setup (venv mode)"
echo "================================================================"

EVAL_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )/.." && pwd )"
VENV_DIR="$EVAL_ROOT/.venv"

# 1. Ensure python3-venv is available (Ubuntu 24 needs python3.12-venv)
echo "📦 Checking for python3 venv support..."
if ! python3 -c "import venv" 2>/dev/null; then
    echo "  Installing python3-venv via apt (needs sudo)..."
    sudo apt-get update -q
    sudo apt-get install -y python3-venv python3-full
fi
echo "✓ venv module OK"
echo ""

# 2. Create the venv (skip if it already exists)
if [ ! -d "$VENV_DIR" ]; then
    echo "📦 Creating venv at $VENV_DIR..."
    python3 -m venv "$VENV_DIR"
    echo "✓ venv created"
else
    echo "ℹ  venv already exists at $VENV_DIR (reusing it)"
fi
echo ""

# 3. Activate and install deps INSIDE the venv
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

echo "📦 Upgrading pip inside venv..."
pip install -q --upgrade pip wheel setuptools

echo "📦 Installing Python packages inside venv..."
pip install -q "vllm>=0.6.3"          # inference engine
pip install -q transformers           # tokenizers / chat templates
pip install -q accelerate
pip install -q pandas openpyxl        # .xlsx reading
pip install -q pyyaml
pip install -q huggingface_hub

echo "✓ Packages installed in $VENV_DIR"
echo ""

# 4. HuggingFace login (same token as your training script)
export HUGGINGFACE_TOKEN="${HUGGINGFACE_TOKEN:-${TOKEN_POR_ENTORNO}}"
python3 -c "
from huggingface_hub import login
import os
login(token=os.environ['HUGGINGFACE_TOKEN'])
print('✓ HuggingFace login OK')
"

# 5. GPU check
echo ""
echo "🔍 GPU check:"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv

NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)
echo ""
echo "✓ $NUM_GPUS GPUs available"
echo ""

# 6. Instructions
echo "================================================================"
echo "  Setup complete. Next steps:"
echo "================================================================"
echo "  1. Upload your Excel to:  $EVAL_ROOT/preguntas_eunacom.xlsx"
echo ""
echo "  2. Run scripts directly — they auto-activate the venv:"
echo "       bash $EVAL_ROOT/scripts/smoke_test.sh \\"
echo "            $EVAL_ROOT/preguntas_eunacom.xlsx"
echo ""
echo "       bash $EVAL_ROOT/scripts/run_all_sequential.sh \\"
echo "            $EVAL_ROOT/preguntas_eunacom.xlsx"
echo ""
echo "  3. If you want to use the venv manually (e.g. for python REPL):"
echo "       source $VENV_DIR/bin/activate"
echo "================================================================"
