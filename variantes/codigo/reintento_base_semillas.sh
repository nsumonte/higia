#!/usr/bin/env bash
# Reintento de las 5 semillas del BASE: fallaron porque los procesos que se
# mataron al redirigir de eval_incorpus a EUNACOM no habian soltado la VRAM
# todavia (9.4 GiB libres de 79). Espera por MARCADOR DE LOG, nunca por pgrep.
set -u
cd /home/nvidia/eunacom_variantes
PY=/home/nvidia/eunacom_eval/.venv/bin/python
export PATH=/home/nvidia/eunacom_eval/.venv/bin:$PATH
export HF_HOME=/data/hf_cache HF_TOKEN="${HF_TOKEN:-${TOKEN_POR_ENTORNO}}"
OUT=eval_out/vllm
LOG=logs/eval_semillas_eu.log

echo "== esperando a que termine el run en curso =="
until grep -qE "semillas terminadas" "$LOG" 2>/dev/null; do sleep 60; done
echo "== libre · $(date) =="
sleep 180     # margen amplio: 8 procesos soltando ~70 GB cada uno
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' '; echo

QS=""; for s in 1 2 3 4 5; do QS="$QS prompts/euS${s}_original_formatted.json"; done
OS=""; for s in 1 2 3 4 5; do OS="$OS $OUT/eu_base__euS${s}.SHARD.jsonl"; done
echo "############ eu_base · 5 semillas (reintento) ############"
pids=()
for g in $(seq 0 7); do
  OSG="${OS//.SHARD./.s${g}.}"
  CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_vllm.py --repo Qwen/Qwen3.5-9B \
    --questions $QS --out $OSG --shard "${g}/8" --max_new 4096 \
    --response_format native > "$OUT/eu_base_r_shard${g}.log" 2>&1 &
  pids+=($!)
done
malos=0; for p in "${pids[@]}"; do wait "$p" || malos=$((malos+1)); done
[ "$malos" -eq 0 ] || echo "  ⚠ $malos de 8 shards fallaron"
for s in 1 2 3 4 5; do
  cat "$OUT/eu_base__euS${s}".s*.jsonl > "$OUT/eu_base__euS${s}.jsonl" 2>/dev/null
  "$PY" -c "
import json;R=[json.loads(l) for l in open('$OUT/eu_base__euS${s}.jsonl') if l.strip()]
print('  euS${s}  n=%5d acc=%.4f finished=%.3f'%(len(R),sum(r['ok'] for r in R)/len(R),sum(r['finished'] for r in R)/len(R)))"
done
echo "==== reintento del base terminado · $(date) ===="
