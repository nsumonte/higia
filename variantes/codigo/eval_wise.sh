#!/usr/bin/env bash
# WiSE-FT: los 3 alphas sobre las 1229 (semilla 1) + eval_incorpus.
# Usa 7 GPUs (0-6): la 7 esta reservada para el control de receta.
set -u
cd /home/nvidia/eunacom_variantes
PY=/home/nvidia/eunacom_eval/.venv/bin/python
export PATH=/home/nvidia/eunacom_eval/.venv/bin:$PATH
export HF_HOME=/data/hf_cache HF_TOKEN="${HF_TOKEN:-${TOKEN_POR_ENTORNO}}"
OUT=eval_out/vllm; mkdir -p "$OUT"
QS="prompts/euS1_original_formatted.json prompts/incorpus_original_formatted.json"

for N in wise03 wise05 wise07; do
  echo; echo "############ $N ############"
  pids=()
  for g in $(seq 0 6); do
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_vllm.py \
      --repo "/data/higia_train/vllm/$N" --questions $QS \
      --out "$OUT/${N}__euS1.s${g}.jsonl" "$OUT/${N}__incorpus.s${g}.jsonl" \
      --shard "${g}/7" --max_new 4096 --response_format native \
      > "$OUT/${N}_shard${g}.log" 2>&1 &
    pids+=($!)
  done
  malos=0; for p in "${pids[@]}"; do wait "$p" || malos=$((malos+1)); done
  [ "$malos" -eq 0 ] || echo "  ⚠ $malos de 7 shards fallaron"
  for v in euS1 incorpus; do
    cat "$OUT/${N}__${v}".s*.jsonl > "$OUT/${N}__${v}.jsonl" 2>/dev/null
    "$PY" -c "
import json;R=[json.loads(l) for l in open('$OUT/${N}__${v}.jsonl') if l.strip()]
print('  %-9s n=%5d acc=%.4f finished=%.3f'%('$v',len(R),sum(r['ok'] for r in R)/len(R),sum(r['finished'] for r in R)/len(R)))"
  done
done
echo; echo "==== WiSE-FT evaluado · $(date) ===="
