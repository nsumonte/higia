#!/usr/bin/env bash
# ============================================================
#  cola_generacion.sh — espera a que M1 y M2 liberen las GPUs y genera el CoT.
#
#  Espera por el MARCADOR DEL LOG, no por pgrep: `pkill -f <patron>` mata
#  tambien al proceso que lo lanza cuando el patron aparece en su propia linea
#  de comando, y eso ya se llevo por delante dos esperas en esta sesion.
#
#  1. espera "terminado en" en el log de M2
#  2. SMOKE: 32 items en 1 GPU. Si no acepta ninguno, ABORTA sin lanzar el
#     completo — 13 000 items con el prompt mal son una hora tirada.
#  3. generacion completa en las 8 GPUs
#  4. ensambla el corpus v5 en dry-run, para revisar antes de escribir 300 MB
#
#  Uso:  nohup bash tools/cola_generacion.sh > logs/cola_generacion.log 2>&1 &
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes

M2LOG=logs/m2_idioma.log
echo "== esperando a que termine M2 (marcador 'terminado en' en $M2LOG) =="
until [ -f "$M2LOG" ] && grep -q "terminado en" "$M2LOG" 2>/dev/null; do sleep 60; done
echo "== M2 terminada · $(date) =="
# margen para que los 8 procesos suelten la VRAM
sleep 90

echo
echo "######################################################################"
echo "# 1/3 · SMOKE de generacion (32 items, 1 GPU)"
echo "######################################################################"
SMOKE=1 bash tools/gen_cot.sh || { echo "✗ el smoke fallo, no lanzo el completo"; exit 1; }

ACEPTADOS=$(wc -l < gen/cot_mcq_smoke.jsonl 2>/dev/null || echo 0)
echo "  smoke: $ACEPTADOS items aceptados de 32"
if [ "$ACEPTADOS" -lt 5 ]; then
  echo "✗ el smoke acepto $ACEPTADOS/32. Con esa tasa el completo no vale la pena."
  echo "  Revisa gen/cot_mcq_smoke_shard0.log: probablemente el modelo no cierra"
  echo "  </think> o no emite la linea 'Respuesta: (x)'."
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
echo "Para escribir el corpus, quitar --dry_run."
