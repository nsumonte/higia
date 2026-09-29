#!/usr/bin/env bash
# ============================================================
#  eval_v5.sh — evalua los 3 checkpoints de fin de epoca del SFT sobre v5.
#
#  MISMOS parametros que la corrida de `full_3ep_native` sobre v4
#  (RESPONSE_FORMAT=native, MAX_NEW=1536, las 1229 `original`): el sentido de
#  todo esto es la comparacion contra su 0.7836, y solo vale si nada mas cambia.
#
#  El prompt de eval NO cambia respecto a v4: el corpus v5 guarda el enunciado
#  pelado, sin el andamio de generacion, precisamente para que asi sea.
#
#  Orden: epoca 3 primero (es la comparacion cabecera), luego 1 y 2 para la
#  curva. Si el 3 sale mal y el 1 bien, la conclusion es "tres epocas hacen
#  daño"; si los tres salen igual, es el corpus.
#
#  Uso:  nohup bash tools/eval_v5.sh > logs/eval_v5.log 2>&1 &
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
source ~/higia-uq/.venv/bin/activate
export HF_HOME=/data/hf_cache

CK=/data/higia_train/ckpts/higia_qwen3.5_9b_v5_full_3ep_native

for par in "ep3:checkpoint-2-23376" "ep1:checkpoint-0-7792" "ep2:checkpoint-1-15584"; do
  TAG="${par%%:*}"; DIR="${par##*:}"
  [ -d "$CK/$DIR/tfmr" ] || { echo "✗ falta $CK/$DIR/tfmr"; exit 1; }
  echo
  echo "######################################################################"
  echo "# v5 $TAG · $DIR"
  echo "######################################################################"
  RESPONSE_FORMAT=native MAX_NEW=1536 CONDICIONES=original \
    bash tools/eval_variantes.sh "v5_full_$TAG" "$CK/$DIR/tfmr"
done

echo
echo "######################################################################"
echo "# comparacion contra los baselines de las mismas 1229"
echo "######################################################################"
for T in ep1 ep2 ep3; do
  F=eval_out/v5_full_${T}__original.jsonl
  [ -f "$F" ] || continue
  echo "--- v5 $T contra full v4 ---"
  python3 tools/comparar_par.py --a eval_out/full_3ep_native__original.jsonl \
      --b "$F" --etiquetas "full v4 (3ep)" "full v5 ($T)" | tail -8
done

echo
echo "==== eval de v5 terminada · $(date) ===="
