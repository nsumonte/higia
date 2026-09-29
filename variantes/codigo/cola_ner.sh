#!/usr/bin/env bash
# ============================================================
#  cola_ner.sh — NER clinico sobre texto NO contaminado.
#
#  El test decisivo de §22: alli d03 gano extrayendo fragmentos, pero sobre
#  textos que los SFT tenian en el corpus. Aqui es la misma tarea sobre notas
#  clinicas reales que no ha visto nadie.
#
#  Los 3 datasets van en la MISMA invocacion por shard: reutilizan el motor de
#  vLLM ya cargado, que cuesta ~2 min arrancar. En procesos separados serian
#  8 arranques extra por modelo.
#
#  Espera a que termine CareQA para no pelearse por las GPUs.
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
VENV=/home/nvidia/eunacom_eval/.venv
export PATH="$VENV/bin:$PATH" HF_HOME=/data/hf_cache
PY="$VENV/bin/python"
NGPU=7
DS="distemist,symptemist,drugtemist"

while [ -f logs/careqa.log ] && ! grep -q "FIN_CAREQA" logs/careqa.log; do sleep 30; done
echo "== CareQA terminado, arranca NER =="
nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9 2>/dev/null
sleep 10

declare -a NOM=(base d03 v9 control)
declare -a REPO=("Qwen/Qwen3.5-9B" /data/higia_train/vllm/d03 \
                 /data/higia_train/vllm/v9_top25 /data/higia_train/vllm/control)

mkdir -p eval_out/ner
T0=$(date +%s)
for k in "${!NOM[@]}"; do
  n="${NOM[$k]}"; t0=$(date +%s); pids=()
  echo "==== $n · $(date +%H:%M:%S) ===="
  for g in $(seq 0 $((NGPU-1))); do
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_ner_clinico.py \
      --repo "${REPO[$k]}" --dataset "$DS" --shard "${g}/${NGPU}" \
      --salida "eval_out/ner/${n}_s${g}.jsonl" \
      > "logs/ner_${n}_s${g}.log" 2>&1 &
    pids+=($!)
  done
  malos=0
  for p in "${pids[@]}"; do wait "$p" || malos=$((malos+1)); done
  for d in ${DS//,/ }; do
    cat eval_out/ner/${n}_s*_${d}.jsonl > "eval_out/ner/${n}__${d}.jsonl" 2>/dev/null
    echo "  $n/$d: $(wc -l < eval_out/ner/${n}__${d}.jsonl) docs"
  done
  echo "  ($((($(date +%s)-t0)/60)) min · $malos shards fallidos)"
done
echo "==== total $((($(date +%s)-T0)/60)) min ===="
"$PY" tools/ner_resumen.py
echo "FIN_NER"
