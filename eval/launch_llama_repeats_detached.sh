#!/usr/bin/env bash
# Lanza run_llama_repeats.sh en segundo plano, desacoplado (sobrevive al cierre).
#
#   NREPS=10 TEMP_START=0 TEMP_STEP=0.1 bash scripts/launch_llama_repeats_detached.sh
#
set -uo pipefail
cd ~/eunacom_eval

LOGDIR=./launcher_logs
mkdir -p "$LOGDIR"
TS=$(date +%Y%m%d_%H%M%S)
LOG="$LOGDIR/llama_repeats_${TS}.log"

ENVVARS="NREPS=${NREPS:-10} TP=${TP:-4} TEMP_START=${TEMP_START:-0.0} TEMP_STEP=${TEMP_STEP:-0.1} SEED_BASE=${SEED_BASE:-1000}"

echo "Lanzando Llama en segundo plano..."
nohup setsid env $ENVVARS bash scripts/run_llama_repeats.sh > "$LOG" 2>&1 &
PID=$!
sleep 1
echo "================================================"
echo "  PID        : $PID"
echo "  Log        : $LOG"
echo "  Variables  : $ENVVARS"
echo "================================================"
echo "Monitoreo:"
echo "  tail -f $LOG"
echo "  ls results/runs/llama_*.json | wc -l"
echo "Para detener:"
echo "  pkill -f run_llama_repeats.sh; pkill -f run_eval.py"