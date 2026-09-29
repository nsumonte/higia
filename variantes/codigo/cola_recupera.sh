#!/usr/bin/env bash
# ============================================================
#  cola_recupera.sh — rehace las tres colas que murieron con el disco lleno.
#
#  QUE PASO: ~/.cache/vllm crecio hasta 89G y dejo `/` al 99%. Desde ahi vLLM
#  no arrancaba (Errno 28) y cada shard escribia su .jsonl VACIO. El `cat` no
#  falla al concatenar ficheros vacios, la cola imprimia su FIN_* y el waiter
#  lo daba por terminado. Tres colas perdidas sin un solo error visible.
#
#  Arreglado en dos sitios: `tools/entorno.sh` manda la cache a /data y aborta
#  si quedan <15G, y aqui `verifica()` comprueba que cada fichero tenga el
#  numero de lineas esperado ANTES de seguir.
#
#  Orden:  1) v7 en *TEMIST y NUBes   2) *TEMIST con presupuesto, 5 modelos
#          3) matriz de 6 condiciones, 5 modelos
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
source tools/entorno.sh
PY="$VENV/bin/python"
NGPU=7
export HF_TOKEN="${HF_TOKEN:-${TOKEN_POR_ENTORNO}}"

FALLOS=0
verifica() {   # verifica <fichero> <lineas_esperadas> <etiqueta>
  local f="$1" esp="$2" et="$3"
  local n=0; [ -f "$f" ] && n=$(wc -l < "$f")
  if [ "$n" -lt "$esp" ]; then
    echo "  ✗ $et: $n/$esp lineas — FALLO"; FALLOS=$((FALLOS+1)); return 1
  fi
  echo "  ✓ $et: $n"; return 0
}
limpia_gpu() {
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9 2>/dev/null
  sleep 8
}

declare -a NOM=(base control d03 v9 v7)
declare -a REPO=("Qwen/Qwen3.5-9B" /data/higia_train/vllm/control \
                 /data/higia_train/vllm/d03 /data/higia_train/vllm/v9_top25 \
                 /data/higia_train/vllm/v7_top25_ep2)
T0=$(date +%s)

echo "############ 1/3 · v7 en *TEMIST y NUBes ############"
M=/data/higia_train/vllm/v7_top25_ep2
pids=()
for g in $(seq 0 $((NGPU-1))); do
  CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_ner_clinico.py --repo "$M" \
    --dataset distemist,symptemist,drugtemist --shard "${g}/${NGPU}" \
    --salida "eval_out/ner/v7_s${g}.jsonl" > "logs/ner_v7_s${g}.log" 2>&1 &
  pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || true; done
for d in distemist symptemist drugtemist; do
  cat eval_out/ner/v7_s*_${d}.jsonl > "eval_out/ner/v7__${d}.jsonl" 2>/dev/null
  verifica "eval_out/ner/v7__${d}.jsonl" 240 "v7/ner/$d"
done
limpia_gpu
for v in 1 2 3; do
  pids=()
  for g in $(seq 0 $((NGPU-1))); do
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_nubes.py --repo "$M" --variante "$v" \
      --shard "${g}/${NGPU}" --salida "eval_out/nubes/v7_v${v}.s${g}.jsonl" \
      > "logs/nubes_v7_v${v}_s${g}.log" 2>&1 &
    pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || true; done
  cat eval_out/nubes/v7_v${v}.s*.jsonl > "eval_out/nubes/v7_v${v}.jsonl" 2>/dev/null
  verifica "eval_out/nubes/v7_v${v}.jsonl" 1490 "v7/nubes/v$v"
  limpia_gpu
done

echo "############ 2/3 · *TEMIST con presupuesto (5 modelos) ############"
mkdir -p eval_out/ner_tb
for k in "${!NOM[@]}"; do
  n="${NOM[$k]}"; t0=$(date +%s); pids=()
  echo "==== $n · think_budget=2048 · $(date +%H:%M:%S) ===="
  for g in $(seq 0 $((NGPU-1))); do
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_ner_clinico.py --repo "${REPO[$k]}" \
      --dataset distemist,symptemist,drugtemist --shard "${g}/${NGPU}" \
      --think_budget 2048 --respuesta_max 4096 \
      --salida "eval_out/ner_tb/${n}_s${g}.jsonl" \
      > "logs/nertb_${n}_s${g}.log" 2>&1 &
    pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || true; done
  for d in distemist symptemist drugtemist; do
    cat eval_out/ner_tb/${n}_s*_${d}.jsonl > "eval_out/ner_tb/${n}__${d}.jsonl" 2>/dev/null
    verifica "eval_out/ner_tb/${n}__${d}.jsonl" 240 "$n/$d"
  done
  echo "  ($((($(date +%s)-t0)/60)) min)"
  limpia_gpu
done

echo "############ 3/3 · matriz de 6 condiciones (5 modelos) ############"
CONDS="original shuffle paraphrase noto noto_distractor counterfactual"
OUT=eval_out/vllm
for k in "${!NOM[@]}"; do
  n="m5_${NOM[$k]}"; t0=$(date +%s); pids=()
  echo "==== $n · $(date +%H:%M:%S) ===="
  for g in $(seq 0 $((NGPU-1))); do
    QS=""; OS=""
    for c in $CONDS; do
      QS="$QS prompts/preguntas_${c}_formatted.json"
      OS="$OS $OUT/${n}__${c}.s${g}.jsonl"
    done
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_vllm.py --repo "${REPO[$k]}" \
      --questions $QS --out $OS --shard "${g}/${NGPU}" --max_new 4096 \
      --response_format native > "$OUT/${n}_shard${g}.log" 2>&1 &
    pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || true; done
  for c in $CONDS; do
    cat "$OUT/${n}__${c}".s*.jsonl > "$OUT/${n}__${c}.jsonl" 2>/dev/null
    verifica "$OUT/${n}__${c}.jsonl" 1200 "$n/$c"
  done
  echo "  ($((($(date +%s)-t0)/60)) min)"
  limpia_gpu
done

echo "==== total $((($(date +%s)-T0)/60)) min · $FALLOS ficheros fallidos ===="
df -h / | tail -1
echo "FIN_RECUPERA"
