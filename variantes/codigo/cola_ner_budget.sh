#!/usr/bin/env bash
# ============================================================
#  cola_ner_budget.sh — *TEMIST con cierre forzado del canal.
#
#  §27 quedo NULO: el base agoto los 8192 tokens sin cerrar </think> en 246 de
#  250 documentos, su JSON salio vacio y el F1 de 0.007 media terminacion, no
#  extraccion. Con --think_budget se le corta el razonamiento a 2048 tokens, se
#  le cierra el canal a la fuerza y se le dan 4096 para responder. Asi compite.
#
#  Es la unica forma de contestar la pregunta de §22: ¿la ventaja de d03
#  extrayendo fragmentos sobrevive en texto NO contaminado?
#
#  Se conservan aparte los resultados sin presupuesto (eval_out/ner/<m>__<ds>)
#  para poder comparar el mismo modelo con y sin cierre forzado.
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
source tools/entorno.sh
PY="$VENV/bin/python"
NGPU=7
TB="${TB:-2048}"; RM="${RM:-4096}"

while [ -f logs/v7_todo.log ] && ! grep -q "FIN_V7" logs/v7_todo.log; do sleep 30; done
echo "== v7 terminado, arranca *TEMIST con presupuesto =="
nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9 2>/dev/null
sleep 10

declare -a NOM=(base control d03 v9 v7)
declare -a REPO=("Qwen/Qwen3.5-9B" /data/higia_train/vllm/control \
                 /data/higia_train/vllm/d03 /data/higia_train/vllm/v9_top25 \
                 /data/higia_train/vllm/v7_top25_ep2)

mkdir -p eval_out/ner_tb
T0=$(date +%s)
for k in "${!NOM[@]}"; do
  n="${NOM[$k]}"; t0=$(date +%s); pids=()
  echo "==== $n · think_budget=$TB · $(date +%H:%M:%S) ===="
  for g in $(seq 0 $((NGPU-1))); do
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_ner_clinico.py \
      --repo "${REPO[$k]}" --dataset distemist,symptemist,drugtemist \
      --shard "${g}/${NGPU}" --think_budget "$TB" --respuesta_max "$RM" \
      --salida "eval_out/ner_tb/${n}_s${g}.jsonl" \
      > "logs/nertb_${n}_s${g}.log" 2>&1 &
    pids+=($!)
  done
  malos=0
  for p in "${pids[@]}"; do wait "$p" || malos=$((malos+1)); done
  for d in distemist symptemist drugtemist; do
    cat eval_out/ner_tb/${n}_s*_${d}.jsonl > "eval_out/ner_tb/${n}__${d}.jsonl" 2>/dev/null
    echo "  $n/$d: $(wc -l < eval_out/ner_tb/${n}__${d}.jsonl) docs"
  done
  echo "  ($((($(date +%s)-t0)/60)) min · $malos fallidos)"
done
echo "==== total $((($(date +%s)-T0)/60)) min ===="
echo; echo "######## CON presupuesto forzado ########"
"$PY" tools/ner_resumen.py --dir eval_out/ner_tb
echo; echo "######## SIN presupuesto (para comparar) ########"
"$PY" tools/ner_resumen.py --dir eval_out/ner
echo "FIN_NERTB"
