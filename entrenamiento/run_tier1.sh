#!/usr/bin/env bash
# ============================================================
#  Higia — TIER 1: las cuatro corridas que unifican el paper
#
#  Orden (razonado, no arbitrario):
#   1. qwen_v1_canon   Qwen3.5-9B x corpus v1 x trainer CANONICO x 1ep   ~8 h
#      Las celdas v1/v2 son de abril, con el trainer legacy (LR 2e-5
#      constante, sin prompt_style, truncando por la izquierda). Sin esta
#      corrida, "el filtrado NLL sube de 0,6705 a 0,8047" confunde corpus con
#      trainer. Va primero porque afecta a la afirmacion central sobre datos.
#   2. llama_v4_full   Llama-3.1-8B x v4 x full 1ep                      ~5 h
#   3. llama_v4_top25  Llama-3.1-8B x v4 x top 25% capas 1ep             ~2 h
#      2 y 3 replican el hallazgo principal en una segunda arquitectura. En
#      Llama el SFT SI ayuda (base 0,5224 < v1 0,5696), al reves que en Qwen,
#      asi que es una prediccion falsable: si el parcial gana por preservar el
#      base, en un base debil la ventaja deberia encogerse.
#   4. qwen_top10 / qwen_top50   barrido de fraccion                     ~4 h
#      Con solo top25 medido, el 25% parece elegido a dedo. Con 4 puntos hay
#      curva dosis-respuesta.
#
#  LR: 1e-5 en TODAS. Los top25 ya medidos usaron 1e-5 (no el 3e-5 que trae
#  por defecto run_qwen_top20.sh), asi que el barrido tiene que pasarlo
#  explicito o el confound LR-vs-capas arruina la curva.
#
#  Cada corrida lleva un SMOKE delante que ademas fuerza un guardado, para
#  validar la ruta de save antes de quemar horas.
#
#  Uso:
#    cd ~/higia/shared/train && bash run_tier1.sh
#    SKIP_SMOKE=1 bash run_tier1.sh      # si ya validaste
#    ONLY=llama_v4_full bash run_tier1.sh
# ============================================================
set -uo pipefail

D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CKPTS=/data/higia_train/ckpts
CORPUS_V1=/home/nvidia/higia/shared/data/corpus_v1_176483.json
CORPUS_V4=/home/nvidia/higia/shared/data/corpus_v4_119455.json
ONLY="${ONLY:-}"
SKIP_SMOKE="${SKIP_SMOKE:-0}"

# El token vive en ~/.bashrc en texto plano (pendiente de rotar). Se lee de ahi
# en vez de duplicarlo en este archivo: una copia menos que rotar el dia que toque.
if [ -z "${HF_TOKEN:-}" ]; then
  HF_TOKEN=$(grep -oP '^export HF_TOKEN=\K\S+' "$HOME/.bashrc" 2>/dev/null | tail -1)
fi
export HF_TOKEN
export HF_HOME=/data/hf_cache          # se IGNORA el heredado: ~/.bashrc lo pisa
export WANDB_MODE="${WANDB_MODE:-offline}"

[ -n "$HF_TOKEN" ] || { echo "ERROR: HF_TOKEN vacio y no lo encontre en ~/.bashrc" >&2; exit 1; }

run_one() {  # nombre | lanzador | env extra...
  local name=$1 launcher=$2; shift 2
  [ -n "$ONLY" ] && [ "$ONLY" != "$name" ] && return 0
  local ck="$CKPTS/$name"
  if [ -d "$ck" ] && [ -n "$(ls -A "$ck" 2>/dev/null)" ]; then
    echo "==== [$name] ya tiene checkpoints en $ck — SALTO"; return 0
  fi
  echo "================================================================"
  echo "==== [$name]  $(date '+%F %T')   lanzador=$launcher"
  echo "     $*"
  echo "================================================================"

  if [ "$SKIP_SMOKE" -eq 0 ]; then
    echo "  -- smoke (fuerza un guardado) ..."
    if ! env "$@" EXPERIMENT_NAME="$name" SMOKE=1 bash "$D/$launcher" \
         > "$D/train_logs/${name}_smoke.log" 2>&1; then
      echo "  ✗ [$name] SMOKE FALLO — ver train_logs/${name}_smoke.log; salto la corrida"
      tail -15 "$D/train_logs/${name}_smoke.log" | sed 's/^/     /'
      return 1
    fi
    echo "  ✓ smoke OK"
  fi

  echo "  -- corrida completa ..."
  if env "$@" EXPERIMENT_NAME="$name" bash "$D/$launcher" \
       > "$D/train_logs/${name}.log" 2>&1; then
    echo "  ✓ [$name] listo $(date '+%F %T') · ckpts: $(ls "$ck" 2>/dev/null | tr '\n' ' ')"
  else
    echo "  ✗ [$name] FALLO — ver train_logs/${name}.log"
    tail -15 "$D/train_logs/${name}.log" | sed 's/^/     /'
  fi
}

mkdir -p "$D/train_logs"
echo "################################################################"
echo "# TIER 1 · inicio $(date '+%F %T')"
echo "#   HF_HOME=$HF_HOME · WANDB=$WANDB_MODE · smoke=$([ "$SKIP_SMOKE" -eq 1 ] && echo NO || echo si)"
echo "################################################################"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed 's/^/#  gpu /'
df -h /data | tail -1 | sed 's/^/#  /'
echo

# 1) desconfundir corpus vs trainer -------------------------------
run_one higia_qwen3.5_9b_v1_canon_1ep run_qwen_sft.sh \
  MODEL_PATH=Qwen/Qwen3.5-9B DATA_PATH="$CORPUS_V1" EPOCHS=1 LR=1e-5

# 2) segunda arquitectura, SFT completo ---------------------------
run_one higia_llama3.1_8b_v4_1ep run_llama_sft.sh \
  DATA_PATH="$CORPUS_V4" EPOCHS=1 LR=1e-5

# 3) segunda arquitectura, SFT parcial ----------------------------
#    run_qwen_top20.sh es generico (todo por env); PROMPT_STYLE=llama3 explicito.
run_one higia_llama3.1_8b_v4_top25_1ep run_qwen_top20.sh \
  MODEL_PATH=meta-llama/Llama-3.1-8B-Instruct DATA_PATH="$CORPUS_V4" \
  PROMPT_STYLE=llama3 TRAIN_TOP_FRAC=0.25 TRAIN_LM_HEAD=1 \
  EPOCHS=1 LR=1e-5 GRAD_CKPT=0

# 4) barrido de fraccion en Qwen ----------------------------------
run_one higia_qwen3.5_9b_v4_top10_1ep run_qwen_top20.sh \
  MODEL_PATH=Qwen/Qwen3.5-9B DATA_PATH="$CORPUS_V4" \
  TRAIN_TOP_FRAC=0.10 TRAIN_LM_HEAD=1 EPOCHS=1 LR=1e-5 GRAD_CKPT=0

# GRAD_CKPT=1 OBLIGATORIO aqui: con el 50% de capas entrenables las activaciones
# no caben y da OOM en el paso ~8 (paso dos veces, 2026-08-12 y 2026-08-13).
# No altera resultados, solo memoria/velocidad. Los demas puntos del barrido van
# con 0 porque si caben y es mas rapido.
run_one higia_qwen3.5_9b_v4_top50_1ep run_qwen_top20.sh \
  MODEL_PATH=Qwen/Qwen3.5-9B DATA_PATH="$CORPUS_V4" \
  TRAIN_TOP_FRAC=0.50 TRAIN_LM_HEAD=1 EPOCHS=1 LR=1e-5 GRAD_CKPT="${GRAD_CKPT:-1}"

echo "################################################################"
echo "# TIER 1 TERMINADO $(date '+%F %T')"
echo "#   ckpts : $CKPTS/"
echo "#   logs  : $D/train_logs/"
echo "#"
echo "# Siguiente paso (NO se lanza solo — decide el nivel de eval):"
echo "#   celdas de la tabla principal -> suite UQ completa (~11 h c/u)"
echo "#   puntos del barrido           -> solo accuracy con tools/eval_parallel.sh (~1-2 h)"
echo "################################################################"
