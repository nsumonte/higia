#!/bin/bash
# ================================================================
#  EUNACOM Eval — Higia models (your 4 trained variants)
#
#  Models evaluated (sequentially, with cache cleanup between them):
#    1. nsumonte/higia-llama3.1-8b-medical-es              → llama_v1
#    2. nsumonte/higia-llama3.1-8b-medical-es-v2           → llama_v2
#    3. nsumonte/higia-qwen3.5-9b-medical-es               → qwen_v1
#    4. nsumonte/higia-qwen3.5-9b-medical-es-dataset-v2    → qwen_v2
#
#  Configuration:
#    - chat_template: auto (uses each tokenizer's chat template)
#    - temperature 0.0, max_new_tokens=1024  (same as competitors)
#    - Llama variants: run_eval.py with tp=8
#    - Qwen3.5 variants: run_eval_qwen35.py with tp=4, language_model_only,
#      enable_thinking=False (consistent with the Qwen3.5-9B baseline)
#    - Cache deleted after each model (each Llama ≈ 16 GB, each Qwen ≈ 19 GB)
#
#  Usage:
#    bash run_higia.sh /path/to/preguntas_eunacom.xlsx
#    bash run_higia.sh /path/to/preguntas_eunacom.xlsx --keep-cache
# ================================================================
set -e

_SD="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
# shellcheck source=/dev/null
source "$_SD/_activate_venv.sh"

# ---------- Parse args ----------
KEEP_CACHE=0
QUESTIONS_PATH=""
for arg in "$@"; do
    case "$arg" in
        --keep-cache) KEEP_CACHE=1 ;;
        *) QUESTIONS_PATH="$arg" ;;
    esac
done
QUESTIONS_PATH="${QUESTIONS_PATH:-$HOME/eunacom_eval/preguntas_eunacom.xlsx}"

if [ ! -f "$QUESTIONS_PATH" ]; then
    echo "❌ ERROR: Questions file not found at $QUESTIONS_PATH"
    exit 1
fi

# ---------- Paths ----------
EVAL_ROOT="$( cd "$_SD/.." && pwd )"
RESULTS_DIR="$EVAL_ROOT/results"
LOGS_DIR="$EVAL_ROOT/logs"
CONFIG="$EVAL_ROOT/configs/models.yaml"
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}/hub"

mkdir -p "$RESULTS_DIR" "$LOGS_DIR"

echo "================================================================"
echo "  EUNACOM Eval — Higia models"
echo "================================================================"
echo "  Questions:    $QUESTIONS_PATH"
echo "  Results:      $RESULTS_DIR"
if [ "$KEEP_CACHE" -eq 1 ]; then
    echo "  Cleanup:      DISABLED (--keep-cache)"
else
    echo "  Cleanup:      ENABLED (delete model from cache after each run)"
fi
echo "================================================================"
df -h "$HOME" | head -2
echo ""

# Sanity check: Qwen3.5 needs vLLM nightly + transformers main.
# The run_qwen35_9b.sh script installed them; this just verifies.
echo "🔎 Checking inference stack for Qwen3.5 variants..."
python3 -c "
import vllm, transformers
print(f'  vllm {vllm.__version__}, transformers {transformers.__version__}')
v = tuple(int(x) for x in vllm.__version__.split('.')[:2] if x.isdigit())
if v < (0, 11):
    print('  ⚠  WARNING: vLLM < 0.11 may not support qwen3_5 architecture.')
    print('     If Qwen3.5 models fail to load, run: bash scripts/run_qwen35_9b.sh first')
    print('     (it upgrades to nightly), or install manually:')
    print('       pip install --upgrade --pre vllm --extra-index-url https://wheels.vllm.ai/nightly')
"
echo ""

# ---------- Model list ----------
# Format: name | hf_id | backbone (llama | qwen35)
MODELS=(
    "llama_v1|nsumonte/higia-llama3.1-8b-medical-es|llama"
    "llama_v2|nsumonte/higia-llama3.1-8b-medical-es-v2|llama"
    "qwen_v1|nsumonte/higia-qwen3.5-9b-medical-es|qwen35"
    "qwen_v2|nsumonte/higia-qwen3.5-9b-medical-es-dataset-v2|qwen35"
)

echo "Models to evaluate: ${#MODELS[@]}"
for line in "${MODELS[@]}"; do
    IFS='|' read -r NAME HF_ID BACKBONE <<< "$line"
    echo "  - $NAME  ($HF_ID)  [backbone=$BACKBONE]"
done
echo ""

# ---------- Run each model ----------
for line in "${MODELS[@]}"; do
    IFS='|' read -r NAME HF_ID BACKBONE <<< "$line"
    OUT_JSON="$RESULTS_DIR/${NAME}.json"
    LOG_FILE="$LOGS_DIR/${NAME}.log"

    if [ -f "$OUT_JSON" ]; then
        echo "⏭  Skipping $NAME — output already exists: $OUT_JSON"
        echo "   (delete the file to force re-run)"
        continue
    fi

    echo "================================================================"
    echo "▶  $NAME  ($HF_ID)"
    echo "   backbone=$BACKBONE  →  $OUT_JSON"
    echo "================================================================"

    START=$SECONDS

    if [ "$BACKBONE" = "llama" ]; then
        # Standard runner, tp=8 (Llama-3.1-8B has 32 heads)
        python3 "$_SD/run_eval.py" \
            --model-name "$NAME" \
            --hf-id "$HF_ID" \
            --chat-template "auto" \
            --questions "$QUESTIONS_PATH" \
            --output-dir "$RESULTS_DIR" \
            --tensor-parallel-size 8 \
            --config "$CONFIG" 2>&1 | tee "$LOG_FILE"

    elif [ "$BACKBONE" = "qwen35" ]; then
        # Dedicated Qwen3.5 runner (tp=4, language_model_only, enable_thinking=False)
        python3 "$_SD/run_eval_qwen35.py" \
            --questions "$QUESTIONS_PATH" \
            --output "$OUT_JSON" \
            --config "$CONFIG" \
            --model-id "$HF_ID" \
            --model-name "$NAME" 2>&1 | tee "$LOG_FILE"

    else
        echo "❌ Unknown backbone: $BACKBONE"
        exit 1
    fi

    ELAPSED=$((SECONDS - START))
    echo "✅ $NAME finished in ${ELAPSED}s"

    # ---------- Cleanup ----------
    if [ "$KEEP_CACHE" -eq 0 ]; then
        if [ ! -f "$OUT_JSON" ]; then
            echo "⚠  $OUT_JSON not found — NOT deleting cache (eval may have failed)"
        else
            CACHE_NAME=$(python3 -c "print('models--' + '$HF_ID'.replace('/', '--'))")
            CACHE_PATH="$HF_CACHE/$CACHE_NAME"
            if [ -d "$CACHE_PATH" ]; then
                SIZE=$(du -sh "$CACHE_PATH" 2>/dev/null | cut -f1)
                echo "🗑  Deleting cache: $CACHE_PATH ($SIZE)"
                rm -rf "$CACHE_PATH"
            else
                echo "ℹ  No cache dir at $CACHE_PATH (already gone?)"
            fi
            rm -rf "$HOME/.cache/vllm" 2>/dev/null || true
        fi
    fi

    echo ""
    df -h "$HOME" | head -2
    echo ""
done

echo "================================================================"
echo "✅ All higia models done. Results in: $RESULTS_DIR"
echo "================================================================"
ls -lh "$RESULTS_DIR"/{llama,qwen}_v*.json 2>/dev/null
echo ""
df -h "$HOME" | head -2
