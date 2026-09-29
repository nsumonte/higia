#!/usr/bin/env bash
# ============================================================
#  monitor_train.sh — vigila el SFT de v5 (~32 h) sin inundar de eventos.
#
#  La barra de progreso del trainer usa \r, asi que hay que pasarla por
#  `tr` antes de poder leerla. Formato real:
#    Epoch 1/3:  12%|##   | 950/7792 [1:17:03<9:15:41, 4.87s/it, acc=.., loss=1.24, ..]
#
#  Emite: cada 5% de epoca, cada cambio de epoca, cada checkpoint guardado, y
#  cualquier firma de fallo. Sobre 3 epocas salen ~60 eventos en ~32 h.
#
#  Vigila el fallo ademas del exito: un OOM o un NaN dejan el log quieto, y
#  "quieto" y "entrenando" se ven igual desde fuera. Por eso ademas del
#  progreso se comprueba que el proceso siga vivo Y que el log AVANCE.
#
#  Uso:  bash tools/monitor_train.sh [ruta_del_log]
# ============================================================
set -u
LOG="${1:-/home/nvidia/higia/shared/train_logs/v5_full_3ep_online.log}"
# CKDIR se DERIVA del log, no se cablea: con la ruta fija, al vigilar un run
# distinto se cuentan los checkpoints del experimento equivocado y el monitor
# anuncia guardados que no han ocurrido.
EXP=$(grep -oE "Experimento *: *[a-zA-Z0-9._-]+" "$LOG" 2>/dev/null | head -1 | awk '{print $NF}')
CKDIR="${2:-/data/higia_train/ckpts/$EXP}"

[ -f "$LOG" ] || { echo "❌ no existe el log: $LOG"; exit 1; }

prev=""; prev_ck=0; prev_size=0; quieto=0
while true; do
  # la LINEA entera de la barra, no un recorte: si se extrae de una subcadena
  # ya cortada, campos como el ETA se pierden en silencio.
  BARRA=$(tr '\r' '\n' < "$LOG" 2>/dev/null | grep -E 'Epoch [0-9]+/[0-9]+: +[0-9]+%' | tail -1)
  EP=$(echo "$BARRA" | grep -oE 'Epoch [0-9]+/[0-9]+' | head -1)
  PCT=$(echo "$BARRA" | grep -oE ': +[0-9]+%' | grep -oE '[0-9]+' | head -1)
  LOSS=$(echo "$BARRA" | grep -oE 'loss=[0-9.]+' | tail -1)
  PASO=$(echo "$BARRA" | grep -oE '[0-9]+/[0-9]+ \[' | tr -d ' [' | tail -1)
  ETA=$(echo "$BARRA" | grep -oE '<[0-9:]+,' | tr -d '<,' | tail -1)
  CK=$(ls -d "$CKDIR"/checkpoint-*/ 2>/dev/null | wc -l | tr -d ' ')

  # ¿avanza el log? el tamaño es el testigo mas barato
  SIZE=$(stat -c%s "$LOG" 2>/dev/null || echo 0)
  if [ "$SIZE" -eq "$prev_size" ]; then quieto=$((quieto+1)); else quieto=0; fi
  prev_size=$SIZE

  VIVO=0; pgrep -f "SFT_stage1" >/dev/null && VIVO=1

  if [ "$CK" -gt "$prev_ck" ]; then
    echo "💾 checkpoint guardado ($CK en disco) · $EP $PCT% · $LOSS"
    prev_ck=$CK
  fi

  if [ "$VIVO" -eq 0 ]; then
    if grep -qiE "Entrenamiento completado|Training complete" "$LOG" 2>/dev/null; then
      echo "✅ ENTRENAMIENTO COMPLETADO · $CK checkpoints en $CKDIR"
      exit 0
    fi
    echo "❌ el proceso de entrenamiento NO esta vivo y el log no dice que terminara."
    tr '\r' '\n' < "$LOG" | grep -vE "^wandb:" | tail -6 | sed 's/^/    /'
    exit 1
  fi

  if [ "$quieto" -ge 5 ]; then
    echo "⚠ el log lleva ~10 min sin crecer · $EP $PCT% · proceso vivo pero sin avanzar"
    quieto=0
  fi

  if [ -n "$PCT" ]; then
    cur="$EP|$((PCT / 5))"
    if [ "$cur" != "$prev" ]; then
      echo "· $EP $PCT% ($PASO) · $LOSS · quedan $ETA"
      prev="$cur"
    fi
  fi

  # firmas de fallo
  F=$(tr '\r' '\n' < "$LOG" 2>/dev/null | grep -hE "CUDA out of memory|OutOfMemoryError|Traceback|RuntimeError|loss=nan|loss=inf|Killed|NCCL error" | tail -3)
  if [ -n "$F" ]; then
    echo "❌ firma de fallo en $LOG:"; echo "$F" | sed 's/^/    /'
    exit 1
  fi

  sleep 120
done
