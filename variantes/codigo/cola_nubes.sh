#!/usr/bin/env bash
# ============================================================
#  cola_nubes.sh — NUBes: negacion e incertidumbre en historia clinica real.
#
#  La unica tarea que pregunta si el modelo distingue lo NEGADO de lo AFIRMADO.
#  Todo lo demas que hemos corrido pregunta solo "¿encuentras el hallazgo?".
#
#  Espera al NER para no pelearse por las GPUs.
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
VENV=/home/nvidia/eunacom_eval/.venv
export PATH="$VENV/bin:$PATH" HF_HOME=/data/hf_cache
PY="$VENV/bin/python"
NGPU=7

while [ -f logs/ner.log ] && ! grep -q "FIN_NER" logs/ner.log; do sleep 30; done
echo "== NER terminado, arranca NUBes =="
nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9 2>/dev/null
sleep 10

declare -a NOM=(base d03 v9 control)
declare -a REPO=("Qwen/Qwen3.5-9B" /data/higia_train/vllm/d03 \
                 /data/higia_train/vllm/v9_top25 /data/higia_train/vllm/control)

mkdir -p eval_out/nubes
T0=$(date +%s)
for k in "${!NOM[@]}"; do
  n="${NOM[$k]}"; t0=$(date +%s); pids=()
  echo "==== $n · $(date +%H:%M:%S) ===="
  for g in $(seq 0 $((NGPU-1))); do
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_nubes.py --repo "${REPO[$k]}" \
      --shard "${g}/${NGPU}" --salida "eval_out/nubes/${n}.s${g}.jsonl" \
      > "logs/nubes_${n}_s${g}.log" 2>&1 &
    pids+=($!)
  done
  malos=0
  for p in "${pids[@]}"; do wait "$p" || malos=$((malos+1)); done
  cat eval_out/nubes/${n}.s*.jsonl > "eval_out/nubes/${n}.jsonl" 2>/dev/null
  echo "  $n: $(wc -l < eval_out/nubes/${n}.jsonl) frases · $((($(date +%s)-t0)/60)) min · $malos fallidos"
done
echo "==== total $((($(date +%s)-T0)/60)) min ===="
"$PY" tools/nubes_resumen.py
echo "FIN_NUBES"
