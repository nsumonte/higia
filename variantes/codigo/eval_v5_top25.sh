#!/usr/bin/env bash
# eval del checkpoint final del top25 sobre v5. Cierra el 2x2 corpus x capas.
# Mismos parametros que el full de v5 (max_new=4096, subconjunto `dificiles`)
# para que las dos celdas de la fila v5 sean comparables entre si.
set -u
cd /home/nvidia/eunacom_variantes
source ~/higia-uq/.venv/bin/activate
export HF_HOME=/data/hf_cache
CK=/data/higia_train/ckpts/higia_qwen3.5_9b_v5_top25_3ep_native/checkpoint-2-23376/tfmr
RESPONSE_FORMAT=native MAX_NEW=4096 SUBSET=dificiles CONDICIONES=original \
  bash tools/eval_variantes.sh v5_top25_ep3 "$CK"
echo
echo "### resultado por clase · las dos celdas de v5"
python3 tools/comparar_merges.py --merges v5_full_ep3 v5_top25_ep3
echo
echo "==== eval v5 top25 terminada · $(date) ===="
