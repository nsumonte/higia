#!/usr/bin/env bash
# ============================================================
#  prueba_presupuesto.sh — el test que decide si el largo del razonamiento
#  explica la caída del SFT, sobre el subconjunto apareado de 500.
#
#  A (TECHO) : el BASE con el presupuesto del SFT (600 tok).
#              Si cae a ~81%, la longitud es la causa.
#              Si se queda en ~88%, no lo es y hay que mirar idioma /
#              8 capas / 369 pasos.
#              OJO: es una COTA INFERIOR. Los primeros 600 tokens del base
#              son la apertura de un argumento de ~3000, no un razonamiento
#              corto planificado.
#
#  B (PISO)  : el TOP25 obligado a razonar 1200 tok, el doble de lo que su
#              SFT le enseñó. Si recupera puntos en las difíciles, el
#              presupuesto congelado es lo que le costaba.
#
#  Los baselines NO se re-generan: se sacan por qid de las corridas de 1229
#  que ya existen, que usaron exactamente estos modelos y formatos.
#
#  Uso:  nohup bash tools/prueba_presupuesto.sh > logs/presupuesto_sub500.log 2>&1 &
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
source ~/higia-uq/.venv/bin/activate
export HF_HOME=/data/hf_cache

CKPT=/data/higia_train/ckpts/higia_qwen3.5_9b_v4_top25_3ep_native/checkpoint-2-11103/tfmr

echo "######################################################################"
echo "# A — TECHO: base Qwen3.5-9B con presupuesto de 600 tokens"
echo "######################################################################"
RESPONSE_FORMAT=native MAX_NEW=4096 THINK_BUDGET=600 RESPUESTA_MAX=256 \
SUBSET=sub500 CONDICIONES=original \
  bash tools/eval_variantes.sh base_qwen35 Qwen/Qwen3.5-9B

echo
echo "######################################################################"
echo "# B — PISO: top25_3ep_native obligado a 1200 tokens de razonamiento"
echo "######################################################################"
RESPONSE_FORMAT=native MAX_NEW=2048 THINK_MIN=1200 \
SUBSET=sub500 CONDICIONES=original \
  bash tools/eval_variantes.sh top25_3ep_native "$CKPT"

echo
echo "==== las dos pruebas terminaron · $(date) ===="
