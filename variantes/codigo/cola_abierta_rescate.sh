#!/usr/bin/env bash
# ============================================================
#  cola_abierta_rescate.sh — rehace openbio8 y med42_8 de la corrida `abierta`.
#
#  Ambos habian quedado con 0 registros por fallo del pipeline, no del modelo:
#   · openbio8: su repo no publica chat_template (queda en None) y
#     Template(None) revienta -> se le presta la de Llama-3.1-8B-Instruct,
#     que es la base real de la que sale (la de 3.1 inyecta un bloque system
#     con fecha que el modelo no vio en entrenamiento y lo descoloca).
#   · med42_8:  max_position_embeddings=8192 < el max_model_len de 10992 que
#     pedia el script -> ahora se recorta el presupuesto de SALIDA, nunca el
#     prompt. Es un limite duro de la arquitectura y queda anotado.
#
#  Mismas condiciones que los otros 7 modelos: greedy, --max_new 8192 por
#  defecto, sin think_budget, 7 shards.
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
source tools/entorno.sh
PY="$VENV/bin/python"
NGPU=7
declare -a NOM=(openbio8 med42_8)
declare -a REPO=("aaditya/Llama3-OpenBioLLM-8B" "m42-health/Llama3-Med42-8B")
declare -a EXTRA=("--plantilla_de NousResearch/Meta-Llama-3-8B-Instruct" "")
# a med42_8 solo le faltan los tres de NER: su NUBes si salio (1500 docs) y se
# conserva tal cual, para no mezclarlo con una corrida de presupuesto recortado.
declare -a SETS=("distemist,symptemist,drugtemist,nubes" "distemist,symptemist,drugtemist")

mkdir -p eval_out/abierta logs
for k in "${!NOM[@]}"; do
  n="${NOM[$k]}"; t0=$(date +%s); pids=()
  echo "==== $n · $(date +%H:%M:%S) ===="
  for g in $(seq 0 $((NGPU-1))); do
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_ner_clinico.py \
      --repo "${REPO[$k]}" --dataset "${SETS[$k]}" --shard "${g}/${NGPU}" \
      ${EXTRA[$k]} \
      --salida "eval_out/abierta/${n}.s${g}.jsonl" \
      > "eval_out/abierta/${n}_rescate_s${g}.log" 2>&1 &
    pids+=($!)
  done
  malos=0
  for p in "${pids[@]}"; do wait "$p" || malos=$((malos+1)); done
  for d in ${SETS[$k]//,/ }; do
    cat eval_out/abierta/${n}.s*_${d}.jsonl > "eval_out/abierta/${n}_${d}.jsonl" 2>/dev/null
    echo "  $n/$d: $(wc -l < eval_out/abierta/${n}_${d}.jsonl) docs"
  done
  echo "  shards fallidos: $malos · $(( ($(date +%s)-t0)/60 )) min"
  # esperar a que las GPUs se liberen de verdad antes del siguiente modelo
  for _ in $(seq 1 60); do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)
    [ "$u" -eq 0 ] && break || sleep 10
  done
done
echo "FIN_RESCATE_ABIERTA $(date)"
