#!/usr/bin/env bash
# Corre los 3 modelos Qwen sobre 2 archivos de preguntas, NREPS repeticiones c/u.
# Carga cada (modelo,archivo) UNA vez y repite la generación dentro del proceso.
# Reanudable: salta los <output>__runNN.json que ya existan.
#
#   NREPS=10 TEMP_START=0 TEMP_STEP=0.1 TP=4 bash scripts/run_qwen_repeats.sh
#
# Barrido: run 1 -> temp=TEMP_START, run 2 -> +TEMP_STEP, ... (run 1 a temp 0 = greedy).
set -uo pipefail

cd ~/eunacom_eval
source ~/eunacom_eval/.venv/bin/activate
export HF_HOME=$HOME/.cache/huggingface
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
  [qwen_base]="Qwen/Qwen3.5-9B"
  [qwen_v1]="nsumonte/higia-qwen3.5-9b-medical-es"
  [qwen_v2]="nsumonte/higia-qwen3.5-9b-medical-es-dataset-v2"
)
ORDER=(qwen_base qwen_v1 qwen_v2)

# etiqueta -> archivo de preguntas
declare -A QFILES=(
  [f1]="$DATA/questions_mcq_qwen_formatted1.json"
)
QORDER=(f1)

echo "===================================================="
echo " NREPS=$NREPS  TP=$TP  TEMP: $TEMP_START + (run-1)*$TEMP_STEP  SEED_BASE=$SEED_BASE"
echo " salida: $OUTROOT/<modelo>__<qtag>__runNN.json"
echo "===================================================="

for qtag in "${QORDER[@]}"; do
  qpath="${QFILES[$qtag]}"
  if [[ ! -f "$qpath" ]]; then
    echo "[SKIP] no existe $qpath"; continue
  fi
  for mname in "${ORDER[@]}"; do
    hf="${MODELS[$mname]}"
    base_out="$OUTROOT/${mname}__${qtag}.json"   # el script le añade __runNN
    echo ""
    echo ">>> $mname  ($hf)  |  $qtag  |  $NREPS reps"
    python scripts/run_eval_qwen35.py \
      --questions-json "$qpath" \
      --model-id "$hf" --model-name "${mname}__${qtag}" \
      --output "$base_out" --config ./configs/models.yaml \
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
echo "TODO LISTO. Archivos generados:"
ls -1 "$OUTROOT"/*.json 2>/dev/null | wc -l