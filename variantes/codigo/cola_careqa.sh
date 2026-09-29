#!/usr/bin/env bash
# ============================================================
#  cola_careqa.sh — CareQA_es: el unico benchmark clinico en español LIMPIO.
#
#  0 solape con HEAD-QA (que esta DENTRO de nuestro corpus), 2/1214 con EUNACOM,
#  0 con PeruMedQA. Todo lo demas que medimos esta comprometido: EUNACOM es donde
#  ajustamos, HEAD-QA y CasiMedicos estan en el corpus, y MedExpQA ES CasiMedicos.
#
#  Un modelo a la vez repartido en 7 GPUs (la 8a libre), igual que arg_todos.sh:
#  el base genera el doble de tokens que los SFT, asi que darle una GPU por
#  modelo dejaria a las demas ociosas esperandolo.
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
VENV=/home/nvidia/eunacom_eval/.venv
export PATH="$VENV/bin:$PATH" HF_HOME=/data/hf_cache
PY="$VENV/bin/python"
QS=prompts/careqa_original_formatted.json
OUT=eval_out/vllm
NGPU=7

declare -a NOM=(eu_base d03 v9 control)
declare -a REPO=("Qwen/Qwen3.5-9B" /data/higia_train/vllm/d03 \
                 /data/higia_train/vllm/v9_top25 /data/higia_train/vllm/control)

mkdir -p "$OUT"
T0=$(date +%s)
for k in "${!NOM[@]}"; do
  n="${NOM[$k]}"; t0=$(date +%s); pids=()
  echo "==== $n · $(date +%H:%M:%S) ===="
  for g in $(seq 0 $((NGPU-1))); do
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_vllm.py --repo "${REPO[$k]}" \
      --questions $QS --out "$OUT/${n}__careqa.s${g}.jsonl" \
      --shard "${g}/${NGPU}" --max_new 4096 --response_format native \
      > "$OUT/${n}_careqa_shard${g}.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || true; done
  cat "$OUT/${n}__careqa".s*.jsonl > "$OUT/${n}__careqa.jsonl" 2>/dev/null
  echo "  $n: $(wc -l < $OUT/${n}__careqa.jsonl) · $((($(date +%s)-t0)/60)) min"
done
echo "==== total $((($(date +%s)-T0)/60)) min ===="
"$PY" tools/calibracion.py "$OUT/*__careqa.jsonl"
echo "FIN_CAREQA"
