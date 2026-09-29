#!/usr/bin/env bash
# ============================================================
#  prueba_espera.sh — B2: el piso, esta vez bien.
#
#  B (prohibir el cierre con un LogitsProcessor) se abortó: el modelo concluía
#  igual y rellenaba con repetición y texto chino. Medido en 131 preguntas:
#  93.8% con caracteres CJK, repetición de 5-gramas 0.584 contra 0.027 del
#  baseline, y 129/131 predicciones IDÉNTICAS. Efecto cero, generación basura.
#
#  B2 usa el mecanismo de s1: cuando el modelo cierra antes del piso se le
#  borra el "</think>" y se le inyecta "Espera, antes de concluir voy a revisar
#  las otras alternativas.", hasta 4 veces. Sigue razonando porque tiene algo
#  que revisar, no porque no pueda callarse.
#
#  Qué mirar en la salida, en este orden:
#    1. `esperas` > 0 y think_tokens cerca de 1200 -> el piso se aplicó.
#    2. repetición de 5-gramas y CJK cerca del baseline -> el texto es sano.
#       Si vuelven a dispararse, B2 tampoco mide deliberación y hay que parar.
#    3. recién entonces, la accuracy por quintil de dificultad.
#
#  Uso:  nohup bash tools/prueba_espera.sh > logs/presupuesto_b2.log 2>&1 &
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
source ~/higia-uq/.venv/bin/activate
export HF_HOME=/data/hf_cache

CKPT=/data/higia_train/ckpts/higia_qwen3.5_9b_v4_top25_3ep_native/checkpoint-2-11103/tfmr

echo "######################################################################"
echo "# B2 — PISO por reemplazo: top25 con Espera hasta 1200 tokens"
echo "######################################################################"
# nombre distinto del de B: el sufijo solo codifica THINK_MIN, y B2 usa OTRO
# mecanismo con el mismo piso. Dos corridas que no son la misma medicion no
# pueden compartir nombre de archivo.
# sub200n, no sub500: cada inyeccion de Espera REGENERA desde el punto de corte
# sin reutilizar la KV cache, asi que el coste por pregunta se multiplica por el
# numero de esperas (~2300 tokens efectivos contra ~850 de A). 200 preguntas
# bastan para detectar un efecto del tamaño del de A (-4.8 pts).
# El prefijo lleva 'n' de native: los sub200_* viejos son del formato markdown.
RESPONSE_FORMAT=native MAX_NEW=2048 THINK_MIN=1200 \
SUBSET=sub200n CONDICIONES=original \
  bash tools/eval_variantes.sh top25_3ep_espera "$CKPT"

echo
echo "==== B2 terminado · $(date) ===="
