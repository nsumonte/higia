#!/bin/bash
# ================================================================
#  EUNACOM Eval — Parallel runner
#  Runs up to 8 models SIMULTANEOUSLY, one per GPU (tensor_parallel_size=1).
#
#  Use this when you have ≤8 enabled models in models.yaml and want the
#  whole eval to finish in roughly ONE model's worth of time.
#
#  Caveats:
#   - Each model must fit in a single A100-80GB at bf16. All our 7-8B
#     models fit easily (≈15-17 GB).
#   - If you enable >8 models, the extras will queue behind the first batch.
#
#  Usage:
#    bash run_all_parallel.sh /path/to/preguntas_eunacom.xlsx
# ================================================================
set -e

QUESTIONS_PATH="${1:-$HOME/eunacom_eval/preguntas_eunacom.xlsx}"

if [ ! -f "$QUESTIONS_PATH" ]; then
    echo "❌ ERROR: Questions file not found at $QUESTIONS_PATH"
    echo "   Usage: bash run_all_parallel.sh /path/to/preguntas_eunacom.xlsx"
    exit 1
fi

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
EVAL_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"
RESULTS_DIR="$EVAL_ROOT/results"
LOGS_DIR="$EVAL_ROOT/logs"
CONFIG="$EVAL_ROOT/configs/models.yaml"

mkdir -p "$RESULTS_DIR" "$LOGS_DIR"

NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)
echo "================================================================"
echo "  EUNACOM Eval — Parallel mode (1 GPU per model)"
echo "  Detected GPUs: $NUM_GPUS"
echo "  Questions:  $QUESTIONS_PATH"
echo "================================================================"

# Read enabled models
mapfile -t MODELS < <(python3 - "$CONFIG" <<'PY'
import sys, yaml
with open(sys.argv[1]) as f:
    cfg = yaml.safe_load(f)
for m in cfg["models"]:
    if m.get("enabled", True):
        print(f"{m['name']}\t{m['hf_id']}\t{m['chat_template']}")
PY
)

NUM_MODELS=${#MODELS[@]}
echo "Enabled models: $NUM_MODELS"
if [ "$NUM_MODELS" -gt "$NUM_GPUS" ]; then
    echo "⚠  More models ($NUM_MODELS) than GPUs ($NUM_GPUS) — extras will queue."
fi

# Launch one process per model, pinning each to a different GPU.
PIDS=()
GPU_IDX=0
for line in "${MODELS[@]}"; do
    IFS=$'\t' read -r NAME HF_ID TPL <<< "$line"
    OUT_JSON="$RESULTS_DIR/${NAME}.json"
    LOG_FILE="$LOGS_DIR/${NAME}.log"

    if [ -f "$OUT_JSON" ]; then
        echo "⏭  Skipping $NAME — output already exists"
        continue
    fi

    # If we've used all GPUs, wait for one to free before launching more.
    if [ "$GPU_IDX" -ge "$NUM_GPUS" ]; then
        echo "⏳ All $NUM_GPUS GPUs busy, waiting for one to finish..."
        wait -n  # wait for any child to finish
        # Crude GPU reuse: just decrement; the freed GPU id is whichever
        # finished. For simplicity, we reuse GPU 0 for the next launch.
        GPU_IDX=0
    fi

    echo "▶ Launching $NAME on GPU $GPU_IDX  ($HF_ID)"
    (
        export CUDA_VISIBLE_DEVICES=$GPU_IDX
        python3 "$SCRIPT_DIR/run_eval.py" \
            --model-name "$NAME" \
            --hf-id "$HF_ID" \
            --chat-template "$TPL" \
            --questions "$QUESTIONS_PATH" \
            --output-dir "$RESULTS_DIR" \
            --tensor-parallel-size 1 \
            --config "$CONFIG" > "$LOG_FILE" 2>&1
    ) &
    PIDS+=($!)
    GPU_IDX=$((GPU_IDX + 1))
done

echo ""
echo "Launched ${#PIDS[@]} processes. Waiting for all to finish..."
echo "Tail logs with:  tail -f $LOGS_DIR/*.log"
echo ""

# Wait for all background jobs.
FAIL=0
for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
        FAIL=$((FAIL + 1))
    fi
done

echo "================================================================"
if [ "$FAIL" -eq 0 ]; then
    echo "✅ All ${#PIDS[@]} models finished successfully."
else
    echo "⚠  $FAIL model(s) failed — check $LOGS_DIR/*.log"
fi
echo "Results in: $RESULTS_DIR"
echo "================================================================"
ls -lh "$RESULTS_DIR"
