#!/bin/bash
# ================================================================
# run_probe.sh — Sondas por capa (logit lens), 1 modelo por GPU, en paralelo.
# Lee la pasada GREEDY de results_gen/<model_id>/greedy y usa predictions_greedy.json
# (letra elicitada por el modelo) para bucketear aciertos/errores de forma robusta.
#
# Correr desde la raíz del repo.  Uso:
#   bash run_probe.sh
#   N_QUESTIONS=20 bash run_probe.sh        # smoke (--limit 20)
#   ONLY_TRILINGUAL=1 bash run_probe.sh     # solo Sonda 3, sin GPU
# ================================================================
set -uo pipefail

PROBE="scripts/probe_layerwise.py"
QFILE_LLAMA="data/questions_mcq_llama_formatted.json"
QFILE_QWEN="data/questions_mcq_qwen_formatted.json"
TARGETS="data/targets_trilingual.json"

PKL_BASE="results_gen"          # results_gen/<model_id>/greedy/*_gen.pkl.gz
OUTPUT_DIR="probe_out"
LOG_DIR="logs_probe"

N_QUESTIONS="${N_QUESTIONS:-}"
ONLY_TRILINGUAL="${ONLY_TRILINGUAL:-0}"
MEDICAL_ONLY="${MEDICAL_ONLY:-0}"

EXTRA=""
[ -n "$N_QUESTIONS" ] && EXTRA="$EXTRA --limit $N_QUESTIONS"
[ "$ONLY_TRILINGUAL" -eq 1 ] && EXTRA="$EXTRA --only_trilingual"
[ "$MEDICAL_ONLY" -eq 1 ] && EXTRA="$EXTRA --medical_only"

for f in "$PROBE" "scripts/logit_lens.py" "$QFILE_LLAMA" "$QFILE_QWEN"; do
  [ -f "$f" ] || { echo "ERROR: falta $f"; exit 1; }
done
[ -d "$PKL_BASE" ] || { echo "ERROR: no existe $PKL_BASE (corre run_all.sh primero)"; exit 1; }
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

# run_model hf_repo model_id gpu questions_file
run_model() {
  local hf_repo=$1 model_id=$2 gpu=$3 qfile=$4
  local pkl_dir="$PKL_BASE/$model_id/greedy"
  if [ ! -d "$pkl_dir" ] || [ -z "$(ls -A "$pkl_dir"/*_gen.pkl.gz 2>/dev/null)" ]; then
    echo "  [skip] $model_id: sin pkls en $pkl_dir"; return
  fi
  local hf_arg=""; [ "$ONLY_TRILINGUAL" -eq 1 ] || hf_arg="--hf_repo $hf_repo"
  local pred="$PKL_BASE/$model_id/predictions_greedy.json"
  local pred_arg=""; [ -f "$pred" ] && pred_arg="--predictions_file $pred"

  echo "  GPU ${gpu} | ${model_id}  (pkls: $pkl_dir)"
  CUDA_VISIBLE_DEVICES=$gpu HF_TOKEN="${HF_TOKEN:-}" \
    python "$PROBE" $hf_arg --model_id "$model_id" \
      --questions_file "$qfile" --targets_file "$TARGETS" \
      --pkl_dir "$pkl_dir" --output_dir "$OUTPUT_DIR" \
      --max_subwords 1 $pred_arg $EXTRA \
    > "$LOG_DIR/${model_id}_probe.log" 2>&1 &
  echo "      PID $! -> $LOG_DIR/${model_id}_probe.log"
}

echo ">>> Sondas (6 modelos, 1 por GPU)..."
run_model "nsumonte/higia-llama3.1-8b-medical-es"            "llama_v1"   0 "$QFILE_LLAMA"
run_model "nsumonte/higia-llama3.1-8b-medical-es-v2"         "llama_v2"   1 "$QFILE_LLAMA"
run_model "nsumonte/higia-qwen3.5-9b-medical-es"             "qwen_v1"    2 "$QFILE_QWEN"
run_model "nsumonte/higia-qwen3.5-9b-medical-es-dataset-v2"  "qwen_v2"    3 "$QFILE_QWEN"
run_model "meta-llama/Llama-3.1-8B-Instruct"                 "llama_base" 4 "$QFILE_LLAMA"
run_model "Qwen/Qwen3.5-9B"                                  "qwen_base"  5 "$QFILE_QWEN"
wait
echo "DONE. Figuras/CSV en $OUTPUT_DIR/<model_id>/ ; logs en $LOG_DIR/"
