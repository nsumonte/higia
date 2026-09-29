#!/usr/bin/env bash
# ============================================================
#  Higia — SFT Llama-3.1-8B  |  celda que faltaba del Tier 1
#  accelerate (DeepSpeed ZeRO-3, 8xA100-80GB)
#
#  Por qué existe: las corridas de Llama v1/v2 son de ABRIL, hechas con el
#  trainer legacy (LR 2e-5 constante, sin prompt_style, truncando por la
#  izquierda). No había lanzador de Llama para el trainer canónico, así que la
#  celda Llama x v4 no se podía producir de forma comparable con las de Qwen.
#
#  Diferencias vs run_qwen_sft.sh:
#    - MODEL_PATH = meta-llama/Llama-3.1-8B-Instruct  (gated -> exige HF_TOKEN)
#    - PROMPT_STYLE=llama3 EXPLÍCITO. Con 'auto' el tokenizer de -Instruct SÍ
#      trae chat_template propio, así que no abortaría, pero usaría una plantilla
#      distinta de la que el trainer aplica con llama3 (<|start_header_id|>) y la
#      celda dejaría de ser comparable con las corridas de abril. No lo cambies
#      sin regenerar también los prompts de evaluación.
#    - EPOCHS=1 por defecto: en v4, 3 épocas rinden PEOR que 1 (0,7966 vs 0,8047
#      en Qwen), así que la celda de referencia es 1 época.
# ============================================================
set -euo pipefail

# La raiz se deduce de la UBICACION de este script (ver run_qwen_top20.sh): tras
# mover el proyecto a ~/higia/ el viejo PROJECT_DIR=$HOME/higia_qwen_v3 apuntaba
# a un train/ VACIO. Para relocalizar, usa HIGIA_DIR.
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_DEFAULT_DIR="$(dirname "$_SCRIPT_DIR")"
if [ -n "${PROJECT_DIR:-}" ] && [ "${PROJECT_DIR}" != "$_DEFAULT_DIR" ]; then
  echo "AVISO: PROJECT_DIR viene del entorno ($PROJECT_DIR) y se IGNORA -> $_DEFAULT_DIR"
fi
PROJECT_DIR="${HIGIA_DIR:-$_DEFAULT_DIR}"
cd "$PROJECT_DIR"

VENV="${VENV:-$HOME/higia_qwen_v3/.venv}"
if [ -f "$VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
else
  echo "ERROR: no encontre el venv en $VENV (pasa VENV=/ruta/al/venv)" >&2
  exit 1
fi

TRAINER="${TRAINER:-$PROJECT_DIR/train/SFT_stage1_v3.py}"

MODEL_PATH="${MODEL_PATH:-meta-llama/Llama-3.1-8B-Instruct}"
DATA_PATH="${DATA_PATH:-/home/nvidia/higia/shared/data/corpus_v4_119455.json}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-higia_llama3.1_8b_v4_1ep}"

OUTPUT_DIR="${OUTPUT_DIR:-/data/higia_train/ckpts}"
LOG_DIR="${LOG_DIR:-$PROJECT_DIR/train_logs}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR" "$PROJECT_DIR/configs"

export HF_HOME="${HF_HOME:-/data/hf_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export WANDB_PROJECT="${WANDB_PROJECT:-higia-qwen}"
export WANDB_DIR="${WANDB_DIR:-$LOG_DIR}"
export WANDB_MODE="${WANDB_MODE:-online}"

# ---- Hiperparámetros: IGUALES a run_qwen_sft.sh a propósito ----
# La celda solo es comparable si lo único que cambia es la arquitectura.
LR="${LR:-1e-5}"
WARMUP="${WARMUP:-0.03}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
EPOCHS="${EPOCHS:-1}"
BSZ_PER_GPU="${BSZ_PER_GPU:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-120}"      # 4*8*120 = 3840 efectivo
MAX_SEQ_LEN="${MAX_SEQ_LEN:-2048}"
SEED="${SEED:-42}"
PROMPT_STYLE="${PROMPT_STYLE:-llama3}"
SAVE_EVERY="${SAVE_EVERY:-500}"
MAX_CKPTS="${MAX_CKPTS:-3}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"

# ---- Modo smoke -------------------------------------------
# Este bloque faltaba: el 2026-08-12 un SMOKE=1 se ignoro en silencio y "el
# smoke" entreno el modelo entero (2h16), duplicando la corrida completa.
if [ "${SMOKE:-0}" = "1" ]; then
  EXPERIMENT_NAME="${EXPERIMENT_NAME}_smoke"
  MAX_SAMPLES="${SMOKE_SAMPLES:-960}"
  GRAD_ACCUM=2
  SAVE_EVERY=20
  MAX_CKPTS=2
  EPOCHS=1
  echo ">>> MODO SMOKE: $MAX_SAMPLES muestras, guarda ckpt cada $SAVE_EVERY steps"
fi

# ============================================================
#  GUARDS PRE-FLIGHT — abortar antes de tomar las 8 GPUs
# ============================================================
fail() { echo "ERROR: $*" >&2; exit 1; }

[ -f "$TRAINER" ] || fail "no existe el trainer: $TRAINER"
grep -q -- "--prompt_style" "$TRAINER" \
  || fail "el trainer no soporta --prompt_style: estas apuntando a una version vieja."
[ -f "$DATA_PATH" ] || fail "no existe el dataset: $DATA_PATH"

# Llama-3.1 es gated: sin token, from_pretrained falla DESPUES de tomar las GPUs.
[ -n "${HF_TOKEN:-}" ] || fail "meta-llama/Llama-3.1-8B-Instruct es gated y HF_TOKEN esta vacio.
       export HF_TOKEN=hf_xxx  (y rota el que quedo en ~/.bashrc en texto plano)"
python -c "from huggingface_hub import login; login(token='${HF_TOKEN}'); print('HF login OK')"

N_GPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
[ "$N_GPU" -eq 8 ] || echo "AVISO: detecte $N_GPU GPUs (esperaba 8). El batch efectivo cambia."

# Una GPU ocupada = otro run vivo. Con 8 procesos nuevos encima, OOM garantizado.
BUSY=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000' | wc -l)
[ "$BUSY" -eq 0 ] || fail "$BUSY GPU(s) con memoria ocupada; hay otro proceso corriendo.
       Revisa con: nvidia-smi ; ps aux | grep SFT_stage1 | grep -v grep"

AVAIL=$(df -BG --output=avail /data 2>/dev/null | tail -1 | tr -dc '0-9' || echo 999)
[ "${AVAIL:-999}" -ge 60 ] || fail "solo ${AVAIL}G libres en /data; necesitas >=60G para $MAX_CKPTS checkpoints"

echo "=============================================="
echo " Experimento : $EXPERIMENT_NAME"
echo " Modelo      : $MODEL_PATH   (prompt_style=$PROMPT_STYLE)"
echo " Datos       : $DATA_PATH"
echo " Trainer     : $TRAINER"
echo " LR / warmup : $LR / $WARMUP    grad_clip=$GRAD_CLIP"
echo " Epocas      : $EPOCHS"
echo " Batch efec. : $((BSZ_PER_GPU * N_GPU * GRAD_ACCUM))  (bsz/gpu=$BSZ_PER_GPU x $N_GPU x accum=$GRAD_ACCUM)"
echo " Seq len     : $MAX_SEQ_LEN"
echo " Ckpts       : $OUTPUT_DIR/$EXPERIMENT_NAME"
echo "=============================================="

nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv || true
df -h /data || true

# ---- Config accelerate INLINE ------------------------------
# Un deepspeed_config_file aparte + variables de accelerate da
#   ValueError: When using `deepspeed_config_file`, ... will be ignored
ACCEL_CFG="$PROJECT_DIR/configs/_accelerate_llama.yaml"
cat > "$ACCEL_CFG" << EOF
compute_environment: LOCAL_MACHINE
debug: false
deepspeed_config:
  deepspeed_multinode_launcher: standard
  gradient_accumulation_steps: $GRAD_ACCUM
  gradient_clipping: $GRAD_CLIP
  offload_optimizer_device: none
  offload_param_device: none
  zero3_init_flag: true
  zero3_save_16bit_model: true
  zero_stage: 3
distributed_type: DEEPSPEED
downcast_bf16: 'no'
machine_rank: 0
mixed_precision: bf16
num_machines: 1
num_processes: $N_GPU
rdzv_backend: static
same_network: true
use_cpu: false
EOF
echo "Config accelerate: $ACCEL_CFG (accum=$GRAD_ACCUM, clip=$GRAD_CLIP)"

WANDB_FLAG=()
[ "$WANDB_MODE" = "online" ] && WANDB_FLAG=(--wandb_online)

accelerate launch \
  --config_file "$ACCEL_CFG" \
  --num_processes "$N_GPU" \
  "$TRAINER" \
    --experiment_name "$EXPERIMENT_NAME" \
    --model_path "$MODEL_PATH" \
    --data_path "$DATA_PATH" \
    --prompt_style "$PROMPT_STYLE" \
    --output_dir "$OUTPUT_DIR" \
    --log_dir "$LOG_DIR" \
    --learning_rate "$LR" \
    --warmup_rates "$WARMUP" \
    --max_grad_norm "$GRAD_CLIP" \
    --n_epochs "$EPOCHS" \
    --train_bsz_per_gpu "$BSZ_PER_GPU" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --max_seq_len "$MAX_SEQ_LEN" \
    --max_samples "$MAX_SAMPLES" \
    --weight_decay 0.1 \
    --save_every "$SAVE_EVERY" \
    --max_ckpts "$MAX_CKPTS" \
    --log_every 10 \
    --seed "$SEED" \
    "${WANDB_FLAG[@]}"

# Reanudar tras caida:
#   --resume_from "$OUTPUT_DIR/$EXPERIMENT_NAME/checkpoint-<epoch>-<global_step>"
