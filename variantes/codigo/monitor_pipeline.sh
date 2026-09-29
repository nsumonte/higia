#!/usr/bin/env bash
# ============================================================
#  monitor_pipeline.sh — un evento por CAMBIO DE ESTADO, no por tick.
#
#  Orden actual de la cadena (cambio tras el fallo del primer intento de
#  generacion, que dejo el experimento de idioma por delante):
#
#    1. idioma rama INGLES   (prefill "Let's analyze this case step by step.")
#    2. idioma rama ESPANOL  (prefill "Analicemos este caso paso a paso.")
#    3. generacion de CoT, reintento con max_tokens=6144
#    4. ensamblado v5 en dry-run
#
#  Emite solo al cruzar un decil o al cambiar de fase: ~40 eventos en total en
#  vez de cientos, que es lo que hace que un monitor acabe silenciado.
#
#  Vigila tambien los fallos, no solo el camino feliz: si un proceso muere, el
#  silencio y "sigue corriendo" se ven igual.
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes

N_ID=200
N_MCQ=$(python3 -c "import json;print(len(json.load(open('data/mcq_limpio.json'))))" 2>/dev/null || echo 13003)

cuenta() { cat $1 2>/dev/null | wc -l | tr -d ' '; }
hecho()  { [ -f "$1" ] && grep -q "$2" "$1" 2>/dev/null; }
escalon() { echo $(( $1 * 10 / ${2:-1} )); }

prev=""
vivo_antes=1
while true; do
  PEN=$(cuenta 'eval_out/preen/base_preen__original_shards/shard_*.jsonl')
  PES=$(cuenta 'eval_out/prees/base_prees__original_shards/shard_*.jsonl')
  GEN=$(cuenta 'gen/cot_mcq_shard*.jsonl')
  SMK=$(cuenta 'gen/cot_mcq_smoke.jsonl')

  if hecho logs/cola_generacion2.log "cola de generacion terminada"; then
    echo "✅ CADENA COMPLETA · CoT: $GEN de $N_MCQ · idioma: en=$PEN es=$PES"
    sed -n '/ensamblado del corpus/,$p' logs/cola_generacion2.log | tail -20 | sed 's/^/    /'
    exit 0
  fi

  if ! hecho logs/cola_idioma.log "cola de idioma terminada"; then
    if [ "$PES" -eq 0 ]; then
      fase="idioma · INGLES"; est="$(escalon $PEN $N_ID)"; det="$PEN/$N_ID"
    else
      fase="idioma · ESPANOL"; est="$(escalon $PES $N_ID)"; det="$PES/$N_ID"
    fi
  elif [ "$GEN" -gt 0 ]; then
    fase="generacion · escrita"; est="$(escalon $GEN $N_MCQ)"; det="$GEN/$N_MCQ aceptados"
  else
    # generar_cot_mcq.py escribe su salida AL FINAL (llm.generate() es
    # bloqueante), asi que contar filas deja el monitor ciego dos horas. El
    # progreso real esta en la barra de vLLM de cada shard, que usa \r.
    PCTS=$(for L in gen/cot_mcq_shard*.log; do
             [ -f "$L" ] || continue
             tr '\r' '\n' < "$L" 2>/dev/null | grep -o 'Processed prompts: *[0-9]\+%' | tail -1 | grep -o '[0-9]\+'
           done)
    if [ -n "$PCTS" ]; then
      MED=$(echo "$PCTS" | sort -n | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}')
      NSH=$(echo "$PCTS" | wc -l | tr -d ' ')
      fase="generacion de CoT"; est=$((MED / 10)); det="~${MED}% (mediana de $NSH shards)"
    else
      fase="generacion · arrancando"; est="0"; det="vLLM cargando"
    fi
  fi

  if pgrep -f "eval_accuracy_variantes|generar_cot_mcq" >/dev/null; then vivo=1; else vivo=0; fi

  cur="$fase|$est|$vivo"
  if [ "$cur" != "$prev" ]; then
    if [ "$vivo" -eq 0 ] && [ "$vivo_antes" -eq 1 ]; then
      echo "⚠ sin procesos de trabajo vivos · fase: $fase ($det) · transicion entre fases, o algo murio"
    else
      echo "· $fase: $det"
    fi
    prev="$cur"; vivo_antes="$vivo"
  fi

  for L in logs/cola_idioma.log logs/cola_generacion2.log \
           gen/cot_mcq_shard*.log gen/cot_mcq_smoke_shard*.log; do
    [ -f "$L" ] || continue
    F=$(grep -hE "Traceback|CUDA out of memory|OutOfMemory|RuntimeError|✗ |shards fallaron|Killed" "$L" 2>/dev/null | tail -3)
    if [ -n "$F" ]; then
      echo "❌ $L:"; echo "$F" | sed 's/^/    /'
      # si fallo el smoke, el desglose de rechazos es lo que dice por que
      [ -f gen/cot_mcq_smoke_shard0.log ] && \
        sed -n '/=== shard/,$p' gen/cot_mcq_smoke_shard0.log | sed 's/^/    /'
      exit 1
    fi
  done

  sleep 120
done
