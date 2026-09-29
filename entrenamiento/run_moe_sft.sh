#!/usr/bin/env bash
# ============================================================
#  Higia — SFT Qwen1.5-MoE-A2.7B  (qwen2_moe, 14.3B tot / 2.7B act, 60 expertos)
#  Launcher DEDICADO al MoE. Calcado de run_qwen_sft.sh en lo que funciona;
#  cambia SOLO lo que el MoE necesita:
#    - --prompt_style chatml  (el base trae ChatML del tokenizer)
#    - ZeRO-2 por defecto      (14.3B en 8xA100 sobra; ZeRO-3 da fricción con expertos)
#    - --save_every override   (para checkpoint por época si se quiere)
#    - batch ajustado          (solo 2.7B activos -> cabe más)
#  REQUIERE el parche de SFT_stage1_v3.py (output_router_logits=True si num_experts).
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

# ---- Modelo / datos ----------------------------------------
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen1.5-MoE-A2.7B}"     # base, NO -Chat (atribución limpia)
DATA_PATH="${DATA_PATH:-/home/nvidia/higia/shared/data/corpus_v4_119455.json}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-higia_qwenMoE_v4_3ep}"

OUTPUT_DIR="${OUTPUT_DIR:-/data/higia_train/ckpts}"
LOG_DIR="${LOG_DIR:-$PROJECT_DIR/train_logs}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR" "$PROJECT_DIR/configs"

# ---- HF / caché (todo lo pesado a /data) -------------------
export HF_HOME="${HF_HOME:-/data/hf_cache}"
if [ -n "${HF_TOKEN:-}" ]; then
  python -c "from huggingface_hub import login; login(token='${HF_TOKEN}'); print('HF login OK')"
fi

# ---- W&B ---------------------------------------------------
export WANDB_PROJECT="${WANDB_PROJECT:-higia-qwen-moe}"
export WANDB_DIR="${WANDB_DIR:-$LOG_DIR}"
export WANDB_MODE="${WANDB_MODE:-offline}"

# ---- Estabilidad / perf ------------------------------------
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

# ---- Hiperparámetros ---------------------------------------
PROMPT_STYLE="${PROMPT_STYLE:-chatml}"   # <- MoE: ChatML del tokenizer
LR="${LR:-1e-5}"
WARMUP="${WARMUP:-0.03}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
EPOCHS="${EPOCHS:-3}"
# MoE: solo 2.7B activos -> cabe más batch. bsz 8 x 8 x accum 60 = 3840 (igual efectivo).
BSZ_PER_GPU="${BSZ_PER_GPU:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-60}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-2048}"
SAVE_EVERY="${SAVE_EVERY:-500}"          # override para checkpoint por época
MAX_CKPTS="${MAX_CKPTS:-3}"
SEED="${SEED:-42}"
ZERO_STAGE="${ZERO_STAGE:-2}"            # <- MoE: ZeRO-2 por defecto (cambia a 3 si OOM)

echo "=============================================="
echo " Experimento : $EXPERIMENT_NAME   [MoE]"
echo " Modelo      : $MODEL_PATH"
echo " Datos       : $DATA_PATH"
echo " prompt_style: $PROMPT_STYLE"
echo " ZeRO stage  : $ZERO_STAGE"
echo " Batch efec. : $((BSZ_PER_GPU * 8 * GRAD_ACCUM))  (bsz/gpu=$BSZ_PER_GPU x 8 x accum=$GRAD_ACCUM)"
echo " Seq len     : $MAX_SEQ_LEN   save_every=$SAVE_EVERY  epochs=$EPOCHS"
echo "=============================================="

# ---- Guarda: el parche MoE tiene que estar aplicado --------
if ! grep -q "output_router_logits" "$TRAINER"; then
  echo "✗ ERROR: SFT_stage1_v3.py NO tiene el parche 'output_router_logits'."
  echo "  Sin él, la aux_loss de balanceo NO se calcula y el router puede colapsar."
  echo "  Aplica el CAMBIO 1 antes de entrenar el MoE."
  exit 1
fi
echo "✓ Parche output_router_logits presente."

nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv || true
df -h /data || true

# ---- Config accelerate INLINE (ZeRO parametrizable) --------
mkdir -p "$PROJECT_DIR/configs"
ACCEL_CFG="$PROJECT_DIR/configs/_accelerate_moe.yaml"
if [ "$ZERO_STAGE" = "3" ]; then
  ZERO_EXTRA=$'  zero3_init_flag: true\n  zero3_save_16bit_model: true'
else
  ZERO_EXTRA=""
fi
cat > "$ACCEL_CFG" << EOF
compute_environment: LOCAL_MACHINE
debug: false
deepspeed_config:
  deepspeed_multinode_launcher: standard
  gradient_accumulation_steps: $GRAD_ACCUM
  gradient_clipping: $GRAD_CLIP
  offload_optimizer_device: none
  offload_param_device: none
  zero_stage: $ZERO_STAGE
$ZERO_EXTRA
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
echo "Config accelerate: $ACCEL_CFG (zero=$ZERO_STAGE, accum=$GRAD_ACCUM)"

# --wandb_online iba hardcodeado -> UsageError si WANDB_MODE=offline sin API key
WANDB_FLAG=()
[ "$WANDB_MODE" = "online" ] && WANDB_FLAG=(--wandb_online)

accelerate launch \
  --config_file "$ACCEL_CFG" \
  --num_processes 8 \
  "$TRAINER" \
    --experiment_name "$EXPERIMENT_NAME" \
    --model_path "$MODEL_PATH" \
    --data_path "$DATA_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --log_dir "$LOG_DIR" \
    --prompt_style "$PROMPT_STYLE" \
    --learning_rate "$LR" \
    --warmup_rates "$WARMUP" \
    --max_grad_norm "$GRAD_CLIP" \
    --n_epochs "$EPOCHS" \
    --train_bsz_per_gpu "$BSZ_PER_GPU" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --max_seq_len "$MAX_SEQ_LEN" \
    --weight_decay 0.1 \
    --save_every "$SAVE_EVERY" \
    --max_ckpts "$MAX_CKPTS" \
    --log_every 10 \
    --seed "$SEED" \
    "${WANDB_FLAG[@]}"

# Reanudar tras caída:
#   --resume_from "$OUTPUT_DIR/$EXPERIMENT_NAME/checkpoint-<epoch>-<global_step>"
