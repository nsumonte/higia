#!/usr/bin/env bash
# Epocas 1 y 2 del top25 sobre v5. Da la CURVA, que es lo que distingue
# "los datos ayudan" de "tres epocas memorizan".
#
# La loss por epoca fue 0.92 -> 0.70 -> 0.51: si la 3 esta sobre-memorizada,
# la 1 o la 2 deberian salir mejor que su 0.8620.
#
# Mismos parametros que las otras celdas de v5: max_new=4096, subconjunto
# `dificiles` (469). Epoca 2 primero: si hay un optimo interior, es la
# candidata mas probable.
set -u
cd /home/nvidia/eunacom_variantes
source ~/higia-uq/.venv/bin/activate
export HF_HOME=/data/hf_cache
CK=/data/higia_train/ckpts/higia_qwen3.5_9b_v5_top25_3ep_native

for par in "ep2:checkpoint-1-15584" "ep1:checkpoint-0-7792"; do
  TAG="${par%%:*}"; DIR="${par##*:}"
  [ -d "$CK/$DIR/tfmr" ] || { echo "✗ falta $CK/$DIR/tfmr"; exit 1; }
  echo
  echo "######################################################################"
  echo "# top25 v5 $TAG · $DIR"
  echo "######################################################################"
  RESPONSE_FORMAT=native MAX_NEW=4096 SUBSET=dificiles CONDICIONES=original \
    bash tools/eval_variantes.sh "v5_top25_$TAG" "$CK/$DIR/tfmr"
done

echo
echo "### curva completa del top25 sobre v5"
python3 tools/comparar_merges.py --merges v5_top25_ep1 v5_top25_ep2 v5_top25_ep3 v5_full_ep3
echo
echo "==== curva de epocas terminada · $(date) ===="
