#!/bin/bash
# ================================================================
#  EUNACOM Eval — Smoke test
#  Runs the smallest, fastest model (Llama-3.1-8B-Instruct) on the
#  first 3 questions only, just to verify the whole pipeline works.
#
#  Usage:  bash smoke_test.sh /path/to/preguntas_eunacom.xlsx
# ================================================================
set -e

QUESTIONS_PATH="${1:-$HOME/eunacom_eval/preguntas_eunacom.xlsx}"

if [ ! -f "$QUESTIONS_PATH" ]; then
    echo "❌ ERROR: $QUESTIONS_PATH not found"
    exit 1
fi

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
EVAL_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"

echo "🧪 Smoke test: Llama-3.1-8B-Instruct on first 3 questions, 1 GPU"

CUDA_VISIBLE_DEVICES=0 python3 "$SCRIPT_DIR/run_eval.py" \
    --model-name "smoke_test_llama31" \
    --hf-id "meta-llama/Llama-3.1-8B-Instruct" \
    --chat-template "auto" \
    --questions "$QUESTIONS_PATH" \
    --output-dir "$EVAL_ROOT/results" \
    --tensor-parallel-size 1 \
    --limit 3 \
    --config "$EVAL_ROOT/configs/models.yaml"

echo ""
echo "✅ Smoke test done. Output:"
echo ""
cat "$EVAL_ROOT/results/smoke_test_llama31.json" | python3 -m json.tool | head -80
echo ""
echo "If that looks right, run the full eval:"
echo "  bash $SCRIPT_DIR/run_all_sequential.sh $QUESTIONS_PATH"
