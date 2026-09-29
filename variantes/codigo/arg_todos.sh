#!/usr/bin/env bash
# ============================================================
#  arg_todos.sh — CasiMedicos-Arg sobre todos los modelos.
#
#  UN MODELO A LA VEZ, repartido en las 7 GPUs. La alternativa (un modelo por
#  GPU, los 4 a la vez) no sirve: el base genera ~6x mas tokens que los SFT
#  porque no cierra </think> en buena parte de los casos, asi que el reloj lo
#  marcaria el base con una sola GPU mientras las otras tres estan ociosas.
#  Secuencial con 7 shards por modelo reparte esa carga entre todas.
#
#  La GPU 7 se deja libre.
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
VENV=/home/nvidia/eunacom_eval/.venv
# $VENV/bin TIENE que ir al PATH: vLLM invoca `ninja` como ejecutable y
# llamar al python por ruta directa no lo pone en el PATH.
export PATH="$VENV/bin:$PATH" HF_HOME=/data/hf_cache
PY="$VENV/bin/python"
NGPU="${NGPU:-7}"

declare -a NOM=(base v9 d03 control)
declare -a REPO=("Qwen/Qwen3.5-9B" /data/higia_train/vllm/v9_top25 \
                 /data/higia_train/vllm/d03 /data/higia_train/vllm/control)

mkdir -p eval_out/arg logs
T0=$(date +%s)
for k in "${!NOM[@]}"; do
  n="${NOM[$k]}"; t0=$(date +%s); pids=()
  echo "==== $n · $(date +%H:%M:%S) · $NGPU shards ===="
  for g in $(seq 0 $((NGPU-1))); do
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_argmining.py \
      --repo "${REPO[$k]}" --shard "${g}/${NGPU}" \
      --salida "eval_out/arg/${n}_shard${g}.jsonl" \
      > "logs/arg_${n}_shard${g}.log" 2>&1 &
    pids+=($!)
  done
  malos=0
  for p in "${pids[@]}"; do wait "$p" || malos=$((malos+1)); done
  cat eval_out/arg/${n}_shard*.jsonl > "eval_out/arg/${n}.jsonl" 2>/dev/null
  echo "  $n: $(wc -l < eval_out/arg/${n}.jsonl) casos · $((($(date +%s)-t0)/60)) min · $malos shards fallidos"
done
echo "==== total $((($(date +%s)-T0)/60)) min ===="

ENT=""
for n in "${NOM[@]}"; do
  [ -s "eval_out/arg/${n}.jsonl" ] && ENT="$ENT ${n}=eval_out/arg/${n}.jsonl"
done
"$PY" tools/arg_resumen.py --entrada $ENT
echo "FIN_ARG"
