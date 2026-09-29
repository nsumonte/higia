#!/usr/bin/env bash
# eval del full_3ep_native sobre las 1229 `original`.
# MISMOS parametros que la corrida del top25_3ep_native (max_new 1536, native),
# porque el par full/top25 es la ablacion que quedo pendiente en
# FORMATO_Y_ENTRENAMIENTO.md §9 y solo vale si nada mas cambia.
set -u
cd /home/nvidia/eunacom_variantes
source ~/higia-uq/.venv/bin/activate
export HF_HOME=/data/hf_cache
RESPONSE_FORMAT=native MAX_NEW=1536 CONDICIONES=original \
  bash tools/eval_variantes.sh full_3ep_native \
    /data/higia_train/ckpts/higia_qwen3.5_9b_v4_full_3ep_native/checkpoint-2-11103/tfmr
