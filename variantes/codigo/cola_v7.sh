#!/usr/bin/env bash
# ============================================================
#  cola_v7.sh — v7_top25_ep2 sobre todo lo que se añadió en la Parte 5.
#
#  v7 tenia EUNACOM (5 semillas, 0.8693) pero no CareQA, ni CasiMedicos-Arg,
#  ni *TEMIST, ni NUBes. Se le pasan los mismos protocolos y el mismo numero
#  de repeticiones que a los demas para que entre en la tabla sin asteriscos.
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
source tools/entorno.sh
PY="$VENV/bin/python"
NGPU=7
M=/data/higia_train/vllm/v7_top25_ep2
T0=$(date +%s)

echo "######## 1/5 · CareQA, 5 barajados ########"
for s in 1 2 3 4 5; do
  pids=()
  for g in $(seq 0 $((NGPU-1))); do
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_vllm.py --repo "$M" \
      --questions "prompts/careqaS${s}_original_formatted.json" \
      --out "eval_out/vllm/eu_v7__careqaS${s}.s${g}.jsonl" --shard "${g}/${NGPU}" \
      --max_new 4096 --response_format native \
      > "eval_out/vllm/v7_careqaS${s}_${g}.log" 2>&1 &
    pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || true; done
  cat eval_out/vllm/eu_v7__careqaS${s}.s*.jsonl > "eval_out/vllm/eu_v7__careqaS${s}.jsonl" 2>/dev/null
  echo "  s${s}: $(wc -l < eval_out/vllm/eu_v7__careqaS${s}.jsonl)"
done

echo "######## 2/5 · PeruMedQA ########"
pids=()
for g in $(seq 0 $((NGPU-1))); do
  CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_vllm.py --repo "$M" \
    --questions prompts/peru22_original_formatted.json \
    --out "eval_out/vllm/eu_v7__peru22.s${g}.jsonl" --shard "${g}/${NGPU}" \
    --max_new 4096 --response_format native \
    > "eval_out/vllm/v7_peru_${g}.log" 2>&1 &
  pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || true; done
cat eval_out/vllm/eu_v7__peru22.s*.jsonl > eval_out/vllm/eu_v7__peru22.jsonl 2>/dev/null
echo "  peru22: $(wc -l < eval_out/vllm/eu_v7__peru22.jsonl)"

echo "######## 3/5 · CasiMedicos-Arg ########"
pids=()
for g in $(seq 0 $((NGPU-1))); do
  CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_argmining.py --repo "$M" \
    --shard "${g}/${NGPU}" --salida "eval_out/arg/v7_shard${g}.jsonl" \
    > "logs/arg_v7_s${g}.log" 2>&1 &
  pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || true; done
cat eval_out/arg/v7_shard*.jsonl > eval_out/arg/v7.jsonl 2>/dev/null
echo "  arg: $(wc -l < eval_out/arg/v7.jsonl)"

echo "######## 4/5 · *TEMIST ########"
pids=()
for g in $(seq 0 $((NGPU-1))); do
  CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_ner_clinico.py --repo "$M" \
    --dataset distemist,symptemist,drugtemist --shard "${g}/${NGPU}" \
    --salida "eval_out/ner/v7_s${g}.jsonl" > "logs/ner_v7_s${g}.log" 2>&1 &
  pids+=($!); done
for p in "${pids[@]}"; do wait "$p" || true; done
for d in distemist symptemist drugtemist; do
  cat eval_out/ner/v7_s*_${d}.jsonl > "eval_out/ner/v7__${d}.jsonl" 2>/dev/null
  echo "  ner/$d: $(wc -l < eval_out/ner/v7__${d}.jsonl)"
done

echo "######## 5/5 · NUBes, 3 redacciones ########"
for v in 1 2 3; do
  pids=()
  for g in $(seq 0 $((NGPU-1))); do
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_nubes.py --repo "$M" --variante "$v" \
      --shard "${g}/${NGPU}" --salida "eval_out/nubes/v7_v${v}.s${g}.jsonl" \
      > "logs/nubes_v7_v${v}_s${g}.log" 2>&1 &
    pids+=($!); done
  for p in "${pids[@]}"; do wait "$p" || true; done
  cat eval_out/nubes/v7_v${v}.s*.jsonl > "eval_out/nubes/v7_v${v}.jsonl" 2>/dev/null
  echo "  v${v}: $(wc -l < eval_out/nubes/v7_v${v}.jsonl)"
done

echo "==== total $((($(date +%s)-T0)/60)) min ===="
"$PY" tools/tabla_resumen.py
echo "FIN_V7"
