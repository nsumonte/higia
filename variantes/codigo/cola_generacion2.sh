#!/usr/bin/env bash
# ============================================================
#  cola_generacion2.sh — reintento de la generacion, DETRAS del experimento de
#  idioma (que ya esta ocupando las 8 GPUs).
#
#  Que cambia respecto al primer intento:
#    max_tokens 2048 -> 6144. Con 2048 la aceptacion fue 0/32 y 98 de 128
#    muestras no cerraban </think>: el think del base promedia 2758 tokens.
#    Era truncacion, no mala calidad.
#
#  El PATH del venv ya esta arreglado en gen_cot.sh (vLLM invoca `ninja` como
#  ejecutable y llamar al python del venv por ruta directa no lo pone en PATH).
#
#  Uso:  nohup bash tools/cola_generacion2.sh > logs/cola_generacion2.log 2>&1 &
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes

IDLOG=logs/cola_idioma.log
# Reconoce TODAS las salidas de la fase anterior, no solo la feliz: si el
# waiter solo mira el exito, un fallo lo deja colgado con las GPUs libres.
FIN='cola de idioma terminada|shards fallaron|Traceback'
echo "== esperando a que termine el experimento de idioma =="
until [ -f "$IDLOG" ] && grep -qE "$FIN" "$IDLOG" 2>/dev/null; do sleep 60; done
if ! grep -q "cola de idioma terminada" "$IDLOG" 2>/dev/null; then
  echo "⚠ la cola de idioma no termino limpia; sigo igual, son independientes."
fi
echo "== idioma terminado · $(date) =="
sleep 120   # margen amplio: 8 procesos soltando ~18 GB cada uno

echo
echo "######################################################################"
echo "# 1/3 · SMOKE con max_tokens=6144 (32 items, 1 GPU)"
echo "######################################################################"
rm -f gen/cot_mcq_smoke.jsonl gen/cot_mcq_smoke_shard*.log
SMOKE=1 bash tools/gen_cot.sh

ACEPTADOS=$(wc -l < gen/cot_mcq_smoke.jsonl 2>/dev/null || echo 0)
echo "  smoke: $ACEPTADOS items aceptados de 32"
if [ "$ACEPTADOS" -lt 5 ]; then
  echo "✗ el smoke acepto $ACEPTADOS/32; no lanzo el completo."
  echo "  Mira el desglose de rechazos en gen/cot_mcq_smoke_shard0.log:"
  sed -n '/=== shard/,$p' gen/cot_mcq_smoke_shard0.log 2>/dev/null | sed 's/^/    /'
  exit 1
fi

echo
echo "######################################################################"
echo "# 2/3 · generacion completa (8 GPUs)"
echo "######################################################################"
bash tools/gen_cot.sh || exit 1

echo
echo "######################################################################"
echo "# 3/3 · ensamblado del corpus v5 (DRY-RUN)"
echo "######################################################################"
source ~/higia-uq/.venv/bin/activate
python3 tools/construir_corpus_v5.py --cot gen/cot_mcq.jsonl --pct_mcq 5 --dry_run

echo
echo "==== cola de generacion terminada · $(date) ===="
