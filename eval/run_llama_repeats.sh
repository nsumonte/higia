#!/usr/bin/env bash
# Corre los 3 modelos Llama sobre questions_mcq_llama_formatted1.json, NREPS reps c/u,
# con barrido de temperatura. Usa run_eval.py --chat-template formatted (prompt crudo
# alineado con el logit lens). Carga cada modelo UNA vez. Reanudable.
#
#   NREPS=10 TEMP_START=0 TEMP_STEP=0.1 TP=4 bash scripts/run_llama_repeats.sh
#
set -uo pipefail

cd ~/eunacom_eval
source ~/eunacom_eval/.venv/bin/activate
export HF_HOME=$HOME/.cache/huggingface
export VLLM_WORKER_MULTIPROC_METHOD=spawn
DATA=~/interpret_medical_models_zh/data

NREPS=${NREPS:-10}
TP=${TP:-4}
TEMP_START=${TEMP_START:-0.0}
TEMP_STEP=${TEMP_STEP:-0.1}
SEED_BASE=${SEED_BASE:-1000}
OUTROOT=./results/runs
mkdir -p "$OUTROOT"

# modelo_corto -> hf_id
declare -A MODELS=(
  [llama_base]="meta-llama/Llama-3.1-8B-Instruct"
  [llama_v1]="nsumonte/higia-llama3.1-8b-medical-es"
  [llama_v2]="nsumonte/higia-llama3.1-8b-medical-es-v2"
)
ORDER=(llama_base llama_v1 llama_v2)

# etiqueta -> archivo de preguntas (Llama)
declare -A QFILES=(
  [f1]="$DATA/questions_mcq_llama_formatted1.json"
)
QORDER=(f1)

echo "===================================================="
echo " LLAMA | NREPS=$NREPS  TP=$TP  TEMP: $TEMP_START + (run-1)*$TEMP_STEP  SEED_BASE=$SEED_BASE"
echo " salida: $OUTROOT/<modelo>__<qtag>__runNN.json"
echo "===================================================="

for qtag in "${QORDER[@]}"; do
  qpath="${QFILES[$qtag]}"
  if [[ ! -f "$qpath" ]]; then
    echo "[SKIP] no existe $qpath"; continue
  fi
  for mname in "${ORDER[@]}"; do
    hf="${MODELS[$mname]}"
    echo ""
    echo ">>> $mname  ($hf)  |  $qtag  |  $NREPS reps"
    python scripts/run_eval.py \
      --model-name "${mname}__${qtag}" --hf-id "$hf" \
      --chat-template formatted --questions-json "$qpath" \
      --output-dir "$OUTROOT" --config ./configs/models.yaml \
      --tensor-parallel-size "$TP" \
      --repeats "$NREPS" --temp-start "$TEMP_START" --temp-step "$TEMP_STEP" \
      --seed-base "$SEED_BASE"
    rc=$?
    if [[ $rc -ne 0 ]]; then
      echo "[ERROR] $mname / $qtag terminó con código $rc"
    fi
  done
done

echo ""
echo "TODO LISTO (Llama). Archivos en $OUTROOT:"
ls -1 "$OUTROOT"/llama_*.json 2>/dev/null | wc -l