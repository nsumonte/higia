#!/usr/bin/env bash
# run_nll.sh — lanza los 8 shards del scorer NLL y espera a que terminen.
# Uso:  nohup bash run_nll.sh > run_nll.log 2>&1 &
set -u

export HF_HOME="${HF_HOME:-/data/hf_cache}"
# export HF_HUB_OFFLINE=1   # descomenta si NO quieres que toque red (ya está en cache)

MODEL="${MODEL:-Qwen/Qwen3.5-9B}"                 # mismo repo id que usaste en SFT
DATA=data/merged_medical_datasets_v2.json
OUT=/data/nll_scores
mkdir -p "$OUT"

echo "== inicio $(date) =="
pids=()
for i in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$i python score_nll_qwen.py \
    --model_path "$MODEL" \
    --data_path  "$DATA" \
    --out_dir    "$OUT" \
    --shard $i/8 --max_seq_len 2048 > "nll_$i.log" 2>&1 &
  pids+=($!)
  echo "  shard $i -> pid ${pids[-1]}"
done

fail=0
for p in "${pids[@]}"; do
  wait "$p" || { echo "!! shard con pid $p falló"; fail=1; }
done
echo "== fin $(date) (fail=$fail) =="
exit $fail
