#!/bin/bash
# ================================================================
#  EUNACOM Eval — Sequential runner
#  Runs every enabled model from configs/models.yaml ONE AT A TIME
#  using all 8 GPUs (tensor_parallel_size=8).
#
#  By default, the HuggingFace cache for each model is DELETED right
#  after its JSON is saved, so the disk never holds more than one model
#  at a time (~16 GB instead of ~130 GB for all 8 models).
#
#  Pass --keep-cache to disable this behaviour.
#
#  Usage:
#    bash run_all_sequential.sh /path/to/preguntas_eunacom.xlsx
#    bash run_all_sequential.sh /path/to/preguntas_eunacom.xlsx --keep-cache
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
    echo "   Usage: bash run_all_sequential.sh /path/to/preguntas_eunacom.xlsx [--keep-cache]"
    exit 1
fi

# ---------- Paths ----------
SCRIPT_DIR="$_SD"
EVAL_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"
RESULTS_DIR="$EVAL_ROOT/results"
LOGS_DIR="$EVAL_ROOT/logs"
CONFIG="$EVAL_ROOT/configs/models.yaml"
HF_CACHE="${HF_HOME:-$HOME/.cache/huggingface}/hub"

mkdir -p "$RESULTS_DIR" "$LOGS_DIR"

echo "================================================================"
echo "  EUNACOM Eval — Sequential mode (8 GPUs per model)"
echo "  Questions:    $QUESTIONS_PATH"
echo "  Results:      $RESULTS_DIR"
echo "  Logs:         $LOGS_DIR"
echo "  HF cache:     $HF_CACHE"
if [ "$KEEP_CACHE" -eq 1 ]; then
    echo "  Cleanup:      DISABLED (--keep-cache)"
else
    echo "  Cleanup:      ENABLED (delete model from cache after each run)"
fi
echo "================================================================"
df -h "$HOME" | head -2
echo ""

# ---------- Parse enabled models from YAML ----------
mapfile -t MODELS < <(python3 - "$CONFIG" <<'PY'
import sys, yaml
with open(sys.argv[1]) as f:
    cfg = yaml.safe_load(f)
for m in cfg["models"]:
    if m.get("enabled", True):
        tp = m.get("tensor_parallel_size", 8)
        # tab-separated: name | hf_id | chat_template | tp
        print(f"{m['name']}\t{m['hf_id']}\t{m['chat_template']}\t{tp}")
PY
)

echo "Models to evaluate: ${#MODELS[@]}"
for line in "${MODELS[@]}"; do
    IFS=$'\t' read -r NAME HF_ID TPL TP <<< "$line"
    echo "  - $NAME  ($HF_ID)  [template=$TPL, tp=$TP]"
done
echo ""

# ---------- Run each model ----------
for line in "${MODELS[@]}"; do
    IFS=$'\t' read -r NAME HF_ID TPL TP <<< "$line"
    OUT_JSON="$RESULTS_DIR/${NAME}.json"
    LOG_FILE="$LOGS_DIR/${NAME}.log"

    if [ -f "$OUT_JSON" ]; then
        echo "⏭  Skipping $NAME — output already exists: $OUT_JSON"
        echo "   (delete the file to force re-run)"
        continue
    fi

    echo "================================================================"
    echo "▶  $NAME  ($HF_ID)"
    echo "   template=$TPL  tp=$TP  →  $OUT_JSON"
    echo "   log: $LOG_FILE"
    echo "================================================================"

    START=$SECONDS
    python3 "$SCRIPT_DIR/run_eval.py" \
        --model-name "$NAME" \
        --hf-id "$HF_ID" \
        --chat-template "$TPL" \
        --questions "$QUESTIONS_PATH" \
        --output-dir "$RESULTS_DIR" \
        --tensor-parallel-size "$TP" \
        --config "$CONFIG" 2>&1 | tee "$LOG_FILE"

    ELAPSED=$((SECONDS - START))
    echo "✅ $NAME finished in ${ELAPSED}s"

    # ---------- Cleanup (default behaviour) ----------
    if [ "$KEEP_CACHE" -eq 0 ]; then
        if [ ! -f "$OUT_JSON" ]; then
            echo "⚠  $OUT_JSON not found — NOT deleting the model cache (eval may have failed)"
        else
            # Convert "org/model" → "models--org--model"
            CACHE_NAME=$(python3 -c "print('models--' + '$HF_ID'.replace('/', '--'))")
            CACHE_PATH="$HF_CACHE/$CACHE_NAME"
            if [ -d "$CACHE_PATH" ]; then
                SIZE=$(du -sh "$CACHE_PATH" 2>/dev/null | cut -f1)
                echo "🗑  Deleting cache: $CACHE_PATH ($SIZE)"
                rm -rf "$CACHE_PATH"
            else
                echo "ℹ  No cache dir at $CACHE_PATH (already gone?)"
            fi
            # Also drop vLLM compile cache — can be hundreds of MB per model
            rm -rf "$HOME/.cache/vllm" 2>/dev/null || true
        fi
    fi

    echo ""
    df -h "$HOME" | head -2
    echo ""
done

echo "================================================================"
echo "✅ All models done. Results in: $RESULTS_DIR"
echo "================================================================"
ls -lh "$RESULTS_DIR"
echo ""
echo "Final disk usage:"
df -h "$HOME" | head -2