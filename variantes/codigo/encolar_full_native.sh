#!/usr/bin/env bash
# ============================================================================
#  Encola el SFT FULL de Qwen3.5-9B con formato nativo <think>.
#
#  Espera a que las 8 GPUs queden libres (ahora mismo las ocupa la evaluación
#  del base) y entonces lanza el entrenamiento. Pensado para correr con nohup y
#  sobrevivir a que se cierre la sesión:
#
#      cd ~/eunacom_variantes
#      export HF_TOKEN=... WANDB_API_KEY=...
#      nohup bash tools/encolar_full_native.sh > logs/cola_full_native.log 2>&1 &
#
#  Guardado: SAVE_EVERY=925 son 4 intermedios por época (12 en total) y
#  MAX_CKPTS=10 gobierna SOLO los intermedios: los 3 de fin de época llevan un
#  marcador PERMANENTE y no se rotan nunca.
#
#  Para cancelar la cola antes de que arranque: matar este PID.
#  Una vez arrancado el entrenamiento, matar el proceso del trainer.
# ============================================================================
set -euo pipefail

UMBRAL_MB="${UMBRAL_MB:-2000}"      # una GPU se considera libre bajo este uso
ESPERA="${ESPERA:-300}"             # segundos entre comprobaciones
MAX_ESPERA_H="${MAX_ESPERA_H:-24}"  # se rinde pasado este tiempo

fail() { echo "ERROR: $*" >&2; exit 1; }

[ -n "${HF_TOKEN:-}" ]      || fail "exporta HF_TOKEN"
[ -n "${WANDB_API_KEY:-}" ] || fail "exporta WANDB_API_KEY (el run es WANDB_MODE=online)"

LANZADOR="$HOME/higia/shared/train/run_qwen_sft.sh"
TRAINER="$HOME/higia/shared/train/SFT_stage1_v3.py"
DATOS="$HOME/higia/shared/data/corpus_v4_limpio.json"

# --- guards ANTES de ponerse a esperar horas -------------------------------
[ -f "$LANZADOR" ] || fail "no existe $LANZADOR"
[ -f "$DATOS" ]    || fail "no existe el corpus $DATOS"
grep -q -- "--response_format" "$TRAINER" \
  || fail "el trainer canónico no tiene --response_format. Aplica el parche:
       python3 ~/eunacom_variantes/tools/patch_formato_nativo.py --aplicar"
grep -q -- "--response_format" "$LANZADOR" \
  || fail "el lanzador no pasa --response_format; revisa run_qwen_sft.sh"

# 3 épocas: 3 checkpoints de fin de época PERMANENTES (excluidos de la rotación
# por el parche patch_ckpt_por_epoca.py) + hasta 10 intermedios rotables, a
# ~17 GB cada uno.
AVAIL=$(df -BG --output=avail /data | tail -1 | tr -dc '0-9')
[ "${AVAIL:-0}" -ge 300 ] || fail "solo ${AVAIL}G libres en /data; para 13 checkpoints de 17G hacen falta ~230G"

echo "=========================================================="
echo " EN COLA: SFT FULL Qwen3.5-9B · formato native · 3 épocas"
echo " esperando 8 GPUs libres (<${UMBRAL_MB}MB cada una)"
echo " comprobación cada ${ESPERA}s, se rinde a las ${MAX_ESPERA_H}h"
echo " inicio de la espera: $(date)"
echo "=========================================================="

LIMITE=$(( MAX_ESPERA_H * 3600 / ESPERA ))
i=0
while :; do
  OCUPADAS=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
             | awk -v u="$UMBRAL_MB" '$1 > u' | wc -l)
  if [ "$OCUPADAS" -eq 0 ]; then
    echo "[$(date +%H:%M:%S)] las 8 GPUs están libres -> lanzando"
    break
  fi
  i=$((i+1))
  if [ "$i" -ge "$LIMITE" ]; then
    fail "pasadas ${MAX_ESPERA_H}h seguían ocupadas $OCUPADAS GPUs; abandono sin lanzar"
  fi
  echo "[$(date +%H:%M:%S)] $OCUPADAS/8 GPUs ocupadas, sigo esperando..."
  sleep "$ESPERA"
done

# margen para que el proceso anterior libere la memoria del todo
sleep 60

cd "$HOME/higia/shared"
LOG="$HOME/higia/shared/train_logs/full_3ep_native_$(date +%F_%H%M).log"

# Mismos hiperparámetros que el top25 de 3 épocas EXCEPTO el LR: el full usa su
# 1e-5 canónico. El top25 usa 3e-5 porque con solo el 25% de los parámetros
# entrenables 1e-5 mueve el modelo muy poco. Es un confound conocido y ya
# documentado en el README del top20; para la ablación estricta habría que
# igualar el LR en los dos brazos.
export HF_HOME="${HF_HOME:-/data/hf_cache}"
RESPONSE_FORMAT=native \
EPOCHS=3 \
GRAD_ACCUM=30 \
LR=1e-5 \
MAX_SEQ_LEN=2048 \
SAVE_EVERY=925 \
MAX_CKPTS=10 \
WANDB_MODE=online \
EXPERIMENT_NAME=higia_qwen3.5_9b_v4_full_3ep_native \
DATA_PATH="$DATOS" \
  nohup bash train/run_qwen_sft.sh > "$LOG" 2>&1 &

PID=$!
echo "[$(date +%H:%M:%S)] lanzado, PID $PID"
echo "  log: $LOG"
echo "  seguimiento: tail -f $LOG"
wait "$PID"
echo "[$(date +%H:%M:%S)] el entrenamiento terminó con código $?"
