#!/usr/bin/env bash
# Lanza run_qwen_repeats.sh en segundo plano, desacoplado de la terminal/notebook.
# Sigue corriendo aunque cierres la sesión SSH o el notebook.
#
#   NREPS=10 TEMP_START=0 TEMP_STEP=0.1 bash scripts/launch_repeats_detached.sh
#
set -uo pipefail
cd ~/eunacom_eval

LOGDIR=./launcher_logs
mkdir -p "$LOGDIR"
TS=$(date +%Y%m%d_%H%M%S)
LOG="$LOGDIR/qwen_repeats_${TS}.log"

# Propaga las variables de entorno al proceso desacoplado
ENVVARS="NREPS=${NREPS:-10} TP=${TP:-4} TEMP_START=${TEMP_START:-0.0} TEMP_STEP=${TEMP_STEP:-0.1} SEED_BASE=${SEED_BASE:-1000}"

echo "Lanzando en segundo plano (sobrevive al cierre de la sesión)..."
nohup setsid env $ENVVARS bash scripts/run_qwen_repeats.sh > "$LOG" 2>&1 &
PID=$!
sleep 1
echo "================================================"
echo "  PID        : $PID"
echo "  Log        : $LOG"
echo "  Variables  : $ENVVARS"
echo "================================================"
echo "Monitoreo:"
echo "  tail -f $LOG"
echo "  ls results/runs/ | wc -l        # cuántos runs llevamos"
echo "Para detener todo:"
echo "  pkill -f run_qwen_repeats.sh; pkill -f run_eval_qwen35.py"