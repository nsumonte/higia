#!/usr/bin/env bash
# Replay on-policy en las GPUs 0-6. La 7 queda LIBRE (uso del usuario).
set -u
cd /home/nvidia/eunacom_variantes
PY=/home/nvidia/eunacom_eval/.venv/bin/python
export PATH=/home/nvidia/eunacom_eval/.venv/bin:$PATH
export HF_HOME=/data/hf_cache HF_TOKEN="${HF_TOKEN:-${TOKEN_POR_ENTORNO}}"
N="${N:-20000}"; NGPU=7
mkdir -p gen
pids=()
for g in $(seq 0 $((NGPU-1))); do
  CUDA_VISIBLE_DEVICES=$g "$PY" tools/gen_replay_onpolicy.py \
    --n "$N" --max_tokens "${MT:-6144}" --shard "${g}/${NGPU}" --salida "gen/replay_onpolicy_s${g}.jsonl" \
    > "gen/replay_s${g}.log" 2>&1 &
  pids+=($!)
done
malos=0; for p in "${pids[@]}"; do wait "$p" || malos=$((malos+1)); done
[ "$malos" -eq 0 ] || echo "  ⚠ $malos de $NGPU shards fallaron — ver gen/replay_s*.log"
cat gen/replay_onpolicy_s*.jsonl > gen/replay_onpolicy.jsonl
echo "==== replay on-policy: $(wc -l < gen/replay_onpolicy.jsonl) de $N · $(date) ===="
grep -h "descartados por" gen/replay_s*.log | sort | uniq -c | head
