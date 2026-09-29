#!/usr/bin/env bash
# ============================================================
#  Higia — TIER 2: barras de error sobre las dos celdas del titular
#
#  El hallazgo principal —el SFT parcial (0,8674) supera al SFT completo
#  (0,8047)— son 6,3 puntos entre DOS corridas unicas. Sin dispersion, un
#  revisor no puede saber si la diferencia es real. Esto lo arregla:
#  dos semillas mas por configuracion (43 y 44), sobre la de 42 ya medida,
#  para llegar a n=3 por celda.
#
#  Que varia con la semilla: el orden del curriculum de Bloom (barajado dentro
#  de cada bucket) y el no-determinismo de GPU. La inicializacion NO varia
#  —se parte de pesos preentrenados—, asi que esta dispersion es una cota
#  INFERIOR de la variabilidad total. Vale decirlo en el paper.
#
#  FASE A: 4 entrenamientos  (~15 h)
#  FASE B: accuracy de las 6 (2 configs x 3 semillas)  (~9 h)
#     Las 6 se miden con el MISMO arnes (tools/eval_parallel.sh), incluidas
#     las de semilla 42 que ya tienen numero por la via del pipeline UQ. Mezclar
#     dos arneses confundiria "efecto de la semilla" con "efecto del arnes".
#
#  Uso:
#    cd ~/higia/shared/train && bash run_tier2.sh
#    ONLY_EVAL=1 bash run_tier2.sh     # saltar entrenamientos
# ============================================================
set -uo pipefail

D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CKPTS=/data/higia_train/ckpts
CORPUS_V4=/home/nvidia/higia/shared/data/corpus_v4_119455.json
PROMPTS=/home/nvidia/higia/shared/data/prompts/questions_mcq_qwen_v3_formatted.json
ONLY_EVAL="${ONLY_EVAL:-0}"

if [ -z "${HF_TOKEN:-}" ]; then
  HF_TOKEN=$(grep -oP '^export HF_TOKEN=\K\S+' "$HOME/.bashrc" 2>/dev/null | tail -1)
fi
export HF_TOKEN
export HF_HOME=/data/hf_cache          # se IGNORA el heredado: ~/.bashrc lo pisa
export WANDB_MODE="${WANDB_MODE:-offline}"
mkdir -p "$D/train_logs"

echo "################################################################"
echo "# TIER 2 · inicio $(date '+%F %T')  ·  n=3 por configuracion"
echo "################################################################"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed 's/^/#  gpu /'
df -h /data | tail -1 | sed 's/^/#  /'
echo

# ---------- FASE A: entrenamientos ----------
entrenar() {  # nombre | lanzador | env...
  local name=$1 launcher=$2; shift 2
  local ck="$CKPTS/$name"
  if [ -d "$ck" ] && [ -n "$(ls -A "$ck" 2>/dev/null)" ]; then
    echo "==== [$name] ya tiene checkpoints — SALTO"; return 0
  fi
  echo "==== [$name]  $(date '+%F %T')"
  if env "$@" EXPERIMENT_NAME="$name" bash "$D/$launcher" \
       > "$D/train_logs/${name}.log" 2>&1; then
    echo "  ✓ [$name] listo $(date '+%F %T')"
  else
    echo "  ✗ [$name] FALLO — ver train_logs/${name}.log"
    tail -12 "$D/train_logs/${name}.log" | sed 's/^/     /'
  fi
}

if [ "$ONLY_EVAL" -eq 0 ]; then
  echo "### FASE A · entrenamientos"
  for s in 43 44; do
    entrenar "higia_qwen3.5_9b_v4_1ep_s${s}" run_qwen_sft.sh \
      MODEL_PATH=Qwen/Qwen3.5-9B DATA_PATH="$CORPUS_V4" EPOCHS=1 LR=1e-5 SEED="$s"
  done
  for s in 43 44; do
    entrenar "higia_qwen3.5_9b_v4_top25_1ep_s${s}" run_qwen_top20.sh \
      MODEL_PATH=Qwen/Qwen3.5-9B DATA_PATH="$CORPUS_V4" \
      TRAIN_TOP_FRAC=0.25 TRAIN_LM_HEAD=1 EPOCHS=1 LR=1e-5 GRAD_CKPT=0 SEED="$s"
  done
fi

# ---------- FASE B: accuracy con un unico arnes ----------
echo
echo "### FASE B · accuracy (tools/eval_parallel.sh, 8 GPUs, mismo arnes para las 6)"
# eval_parallel.sh NO activa venv: lo espera del entorno (su cabecera dice
# "cd ~/higia-uq && source .venv/bin/activate"). En una cadena desatendida eso
# no ocurre y los 8 shards mueren con ModuleNotFoundError: torch. Se activa aqui.
VENV_UQ="${VENV_UQ:-$HOME/higia-uq/.venv}"
if [ -f "$VENV_UQ/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV_UQ/bin/activate"
  echo "  venv: $VENV_UQ  ($(python -c 'import torch;print("torch",torch.__version__)' 2>/dev/null || echo 'SIN TORCH'))"
else
  echo "  ✗ no existe el venv $VENV_UQ — la fase B va a fallar" >&2
fi
evaluar() {  # etiqueta | ruta del ckpt
  local tag=$1 ck=$2
  if [ ! -f "$ck/config.json" ]; then
    echo "  — [$tag] sin checkpoint ($ck) — salto"; return 0
  fi
  if [ -f "$HOME/higia-uq/eval_out/${tag}.jsonl" ]; then
    echo "  = [$tag] ya evaluado — salto"; return 0
  fi
  echo "  -- [$tag] $(date '+%F %T')"
  HIGIA_UQ_DIR="$HOME/higia-uq" bash /home/nvidia/higia/shared/tools/eval_parallel.sh \
    "$tag" "$ck" "$PROMPTS" 8 > "$D/train_logs/eval_${tag}.log" 2>&1 \
    && grep -iE "accuracy|elicit|agree|sin terminar" "$D/train_logs/eval_${tag}.log" | tail -5 | sed 's/^/     /' \
    || echo "     ✗ fallo — ver train_logs/eval_${tag}.log"
}

evaluar t2_full_s42  "$CKPTS/higia_qwen3.5_9b_v4_1ep/checkpoint-0-3732/tfmr"
evaluar t2_full_s43  "$CKPTS/higia_qwen3.5_9b_v4_1ep_s43/checkpoint-0-3732/tfmr"
evaluar t2_full_s44  "$CKPTS/higia_qwen3.5_9b_v4_1ep_s44/checkpoint-0-3732/tfmr"
evaluar t2_top25_s42 "$CKPTS/higia_qwen3.5_9b_v4_top25_1ep/checkpoint-0-3732/tfmr"
evaluar t2_top25_s43 "$CKPTS/higia_qwen3.5_9b_v4_top25_1ep_s43/checkpoint-0-3732/tfmr"
evaluar t2_top25_s44 "$CKPTS/higia_qwen3.5_9b_v4_top25_1ep_s44/checkpoint-0-3732/tfmr"

echo
echo "################################################################"
echo "# TIER 2 TERMINADO $(date '+%F %T')"
echo "#   ckpts    : $CKPTS/higia_qwen3.5_9b_v4_{1ep,top25_1ep}_s{43,44}"
echo "#   accuracy : ~/higia-uq/eval_out/t2_*.jsonl"
echo "#   Resumen:  python $D/resumen_tier2.py"
echo "################################################################"
