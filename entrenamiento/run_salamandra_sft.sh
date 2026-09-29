#!/usr/bin/env bash
# ============================================================
#  Higia — SFT Salamandra-7b (base)  |  RUN Salamandra (Fase 1)
#  accelerate (DeepSpeed ZeRO-3, 8xA100-80GB) + W&B online
#  Diferencias vs Qwen: --prompt_style salamandra (plantilla propia, EOS nativo </s>)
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
[ -f "$TRAINER" ] || { echo "ERROR: no existe el trainer: $TRAINER" >&2; exit 1; }

MODEL_PATH="${MODEL_PATH:-BSC-LT/salamandra-7b}"     # base general (NO el TA de traducción)
# OJO: el nombre viejo (merged_medical_datasets_v2.json) era enganoso — ese archivo
# ES el corpus v1 de 176.483. Ahora se apunta al nombre correcto y explicito.
DATA_PATH="${DATA_PATH:-/home/nvidia/higia/shared/data/corpus_v1_176483.json}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-higia_salamandra7b_runA_fase1}"

OUTPUT_DIR="${OUTPUT_DIR:-/data/higia_train/ckpts}"
LOG_DIR="${LOG_DIR:-$PROJECT_DIR/train_logs}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

export HF_HOME="${HF_HOME:-/data/hf_cache}"
if [ -n "${HF_TOKEN:-}" ]; then
  python -c "from huggingface_hub import login; login(token='${HF_TOKEN}'); print('HF login OK')"
fi
export WANDB_PROJECT="${WANDB_PROJECT:-higia-salamandra}"
export WANDB_DIR="${WANDB_DIR:-$LOG_DIR}"
export WANDB_MODE="${WANDB_MODE:-online}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

# Hiperparámetros. Salamandra 7B es un base más débil que Qwen -> el SFT debería AYUDAR.
LR="${LR:-1e-5}"
WARMUP="${WARMUP:-0.03}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
EPOCHS="${EPOCHS:-3}"
BSZ_PER_GPU="${BSZ_PER_GPU:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-120}"      # 4*8*120 = 3840
# OJO: re-mide con measure_lengths --model BSC-LT/salamandra-7b --prompt_style salamandra
#      (vocab 256k != Qwen -> el conteo de tokens cambia).
MAX_SEQ_LEN="${MAX_SEQ_LEN:-2048}"
SEED="${SEED:-42}"

echo "=============================================="
echo " Experimento : $EXPERIMENT_NAME"
echo " Modelo      : $MODEL_PATH   (prompt_style=salamandra)"
echo " Datos       : $DATA_PATH"
echo " Batch efec. : $((BSZ_PER_GPU * 8 * GRAD_ACCUM))   Seq len: $MAX_SEQ_LEN"
echo "=============================================="
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv || true
df -h / || true

# Config accelerate inline (igual que Qwen)
mkdir -p "$PROJECT_DIR/configs"
ACCEL_CFG="$PROJECT_DIR/configs/_accelerate_runtime.yaml"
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
num_processes: 8
rdzv_backend: static
same_network: true
use_cpu: false
EOF

# --wandb_online iba hardcodeado -> UsageError si WANDB_MODE=offline sin API key
WANDB_FLAG=()
[ "$WANDB_MODE" = "online" ] && WANDB_FLAG=(--wandb_online)

accelerate launch \
  --config_file "$ACCEL_CFG" \
  --num_processes 8 \
  "$TRAINER" \
    --prompt_style salamandra \
    --experiment_name "$EXPERIMENT_NAME" \
    --model_path "$MODEL_PATH" \
    --data_path "$DATA_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --log_dir "$LOG_DIR" \
    --learning_rate "$LR" \
    --warmup_rates "$WARMUP" \
    --max_grad_norm "$GRAD_CLIP" \
    --n_epochs "$EPOCHS" \
    --train_bsz_per_gpu "$BSZ_PER_GPU" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --max_seq_len "$MAX_SEQ_LEN" \
    --weight_decay 0.1 \
    --save_every 500 \
    --max_ckpts 3 \
    --log_every 10 \
    --seed "$SEED" \
    "${WANDB_FLAG[@]}"

# Reanudar: añade --resume_from "$OUTPUT_DIR/$EXPERIMENT_NAME/checkpoint-<epoch>-<global_step>"