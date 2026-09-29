#!/usr/bin/env bash
# ============================================================
#  cola_merges.sh — la cadena completa, en secuencia.
#
#    1. particion.py   con base + top25 + full sobre las 1229 -> subconjunto
#                      diagnostico (REGRESION + GANANCIA + IMPOSIBLE + control)
#    2. eval_merges.sh los cuatro merges sobre ese subconjunto, uno detras de
#                      otro, cada uno repartido entre las 8 GPUs
#    3. comparar_merges.py  el analisis por clase
#
#  Los baselines del subconjunto NO se re-generan: salen por qid de las
#  corridas de 1229 que ya existen (base 0.8836, top25 0.8153, full 0.7836).
#
#  Uso:  nohup bash tools/cola_merges.sh > logs/cola_merges.log 2>&1 &
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
source ~/higia-uq/.venv/bin/activate
export HF_HOME=/data/hf_cache

echo "######################################################################"
echo "# 1/3 · particion"
echo "######################################################################"
python3 tools/particion.py \
  --modelos base=eval_out/base/base_qwen35__original.jsonl \
            top25=eval_out/top25_3ep_native__original.jsonl \
            full=eval_out/full_3ep_native__original.jsonl \
  --referencia base --control 100 --prefijo dificiles || exit 1

echo
echo "######################################################################"
echo "# 2/3 · eval de los merges"
echo "######################################################################"
bash tools/eval_merges.sh || exit 1

echo
echo "######################################################################"
echo "# 3/3 · analisis por clase"
echo "######################################################################"
python3 tools/comparar_merges.py

echo
echo "==== cola terminada · $(date) ===="
