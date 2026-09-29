#!/bin/bash
# ================================================================
#  EUNACOM Eval — Qwen3.5-9B special runner
#
#  Qwen3.5-9B (Feb 2026) needs:
#    1. vLLM nightly  (>0.10 mainline doesn't have qwen3_5 yet)
#    2. transformers from `main`
#    3. --language-model-only flag (it's multimodal; skip vision encoder)
#    4. tp=4  (4 KV heads can't be split into 8)
#    5. enable_thinking=False  (for fair MCQ benchmarking — no chain-of-thought
#       inside <think>...</think> tags that would inflate token usage and isn't
#       comparable to the other 7 models that don't think by default)
#
#  Usage:
#    bash run_qwen35_9b.sh /path/to/preguntas_eunacom.xlsx
# ================================================================
set -e

_SD="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
# shellcheck source=/dev/null
source "$_SD/_activate_venv.sh"

QUESTIONS_PATH="${1:-$HOME/eunacom_eval/preguntas_eunacom.xlsx}"
if [ ! -f "$QUESTIONS_PATH" ]; then
    echo "❌ ERROR: $QUESTIONS_PATH not found"
    exit 1
fi

EVAL_ROOT="$( cd "$_SD/.." && pwd )"
RESULTS_DIR="$EVAL_ROOT/results"
LOGS_DIR="$EVAL_ROOT/logs"
mkdir -p "$RESULTS_DIR" "$LOGS_DIR"

OUT_JSON="$RESULTS_DIR/qwen35_9b.json"
LOG_FILE="$LOGS_DIR/qwen35_9b.log"

if [ -f "$OUT_JSON" ]; then
    echo "⏭  $OUT_JSON already exists — delete it to re-run"
    exit 0
fi

echo "================================================================"
echo "  Qwen3.5-9B — special runner"
echo "================================================================"
echo "  Output: $OUT_JSON"
echo "  Log:    $LOG_FILE"
echo ""

# -----------------------------------------------------------------
# Upgrade vLLM + transformers in the venv (idempotent — pip skips if same version).
# Qwen3.5 needs nightly vLLM + transformers from main.
#
# Note: the official Qwen3.5 README uses `uv pip install ... --torch-backend=auto`
# but `--torch-backend` is a `uv pip` flag, not standard pip. We use pip's
# --extra-index-url which is enough to pull the nightly wheel.
# -----------------------------------------------------------------
echo "📦 Ensuring vLLM nightly + transformers main are installed..."
pip install -q --upgrade --pre vllm \
    --extra-index-url https://wheels.vllm.ai/nightly
pip install -q --upgrade \
    "transformers @ git+https://github.com/huggingface/transformers.git@main"

echo "✓ Dependencies ready"
echo ""
python3 -c "import vllm, transformers; print(f'  vllm {vllm.__version__}, transformers {transformers.__version__}')"
echo ""

# -----------------------------------------------------------------
# Run the eval with the dedicated Python entrypoint below.
# -----------------------------------------------------------------
START=$SECONDS
python3 "$_SD/run_eval_qwen35.py" \
    --questions "$QUESTIONS_PATH" \
    --output "$OUT_JSON" \
    --config "$EVAL_ROOT/configs/models.yaml" 2>&1 | tee "$LOG_FILE"

ELAPSED=$((SECONDS - START))
echo ""
echo "✅ Done in ${ELAPSED}s"
echo "   Result: $OUT_JSON"

# -----------------------------------------------------------------
# Cleanup model cache (consistent with run_all_sequential.sh default)
# -----------------------------------------------------------------
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}/hub"
CACHE_PATH="$HF_CACHE/models--Qwen--Qwen3.5-9B"
if [ -d "$CACHE_PATH" ] && [ -f "$OUT_JSON" ]; then
    SIZE=$(du -sh "$CACHE_PATH" 2>/dev/null | cut -f1)
    echo "🗑  Deleting cache: $CACHE_PATH ($SIZE)"
    rm -rf "$CACHE_PATH"
fi
rm -rf "$HOME/.cache/vllm" 2>/dev/null || true

df -h "$HOME" | head -2