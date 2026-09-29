#!/usr/bin/env bash
# ============================================================
#  Higia — SFT Qwen3.5-9B  |  RUN A (Fase 1)
#  Lanzador con accelerate (DeepSpeed ZeRO-3, 8xA100-80GB) + W&B online
#  Alineado con el entorno Brev (brev-3o99re0ja) y el train_a100.sh real.
# ============================================================
set -euo pipefail

# ---- Rutas -------------------------------------------------
# La raiz se deduce de la UBICACION de este script, no del entorno, igual que en
# run_qwen_top20.sh. Tras mover el proyecto a ~/higia/ el viejo
# PROJECT_DIR=$HOME/higia_qwen_v3 apuntaba a un train/ VACIO y ningun lanzador
# arrancaba. Para relocalizar de verdad, usa HIGIA_DIR.
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_DEFAULT_DIR="$(dirname "$_SCRIPT_DIR")"
if [ -n "${PROJECT_DIR:-}" ] && [ "${PROJECT_DIR}" != "$_DEFAULT_DIR" ]; then
  echo "AVISO: PROJECT_DIR viene del entorno ($PROJECT_DIR) y se IGNORA."
  echo "       Usando la ubicacion real de este script: $_DEFAULT_DIR"
  echo "       (si quieres otra carpeta, exporta HIGIA_DIR)"
fi
PROJECT_DIR="${HIGIA_DIR:-$_DEFAULT_DIR}"
cd "$PROJECT_DIR"

# El venv sigue viviendo en higia_qwen_v3: tiene transformers desde fuente
# (el estable falla con KeyError qwen3_5). No se movio en la reorganizacion.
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

# Modelo base: repo de HF; baja al cache en /data (NO a /, que es chico: 193G).
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-9B}"

# Dataset. OJO: tu archivo en disco es merged_medical_datasets_v2.json (el v2, 758K).
# El hallazgo previo fue que v2 rinde PEOR que v1 (176K) -> "más datos ≠ mejor".
# Para RUN A idealmente apunta al corpus v1; si solo tienes v2, úsalo pero
# considéralo un baseline, no el óptimo. RUN B usará data/higia_v3_filtered.json.
DATA_PATH="${DATA_PATH:-$PROJECT_DIR/data/merged_medical_datasets_v2.json}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-higia_qwen3.5_9b_runA_fase1}"

# Checkpoints -> /data (cada ckpt de 9B ~18GB; en / se llenaría). Logs -> proyecto (chicos).
OUTPUT_DIR="${OUTPUT_DIR:-/data/higia_train/ckpts}"
LOG_DIR="${LOG_DIR:-$PROJECT_DIR/train_logs}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

# ---- Entorno HF / caché (CRÍTICO: todo lo pesado a /data) ---
export HF_HOME="${HF_HOME:-/data/hf_cache}"
# Login HF para modelos gated (usa tu token del entorno; NO lo hardcodees):
#   export HF_TOKEN=hf_xxxxx     (ROTA el que quedó expuesto en el .sh viejo)
if [ -n "${HF_TOKEN:-}" ]; then
  python -c "from huggingface_hub import login; login(token='${HF_TOKEN}'); print('HF login OK')"
fi

# ---- Weights & Biases --------------------------------------
#   export WANDB_API_KEY=xxxxx   (ROTA el que quedó expuesto en el .sh viejo)
export WANDB_PROJECT="${WANDB_PROJECT:-higia-qwen}"
export WANDB_DIR="${WANDB_DIR:-$LOG_DIR}"
export WANDB_MODE="${WANDB_MODE:-online}"
# (opcional) export WANDB_ENTITY="tu_entidad"

# ---- Env de estabilidad/perf (como en tu train_a100.sh) -----
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

# ---- Hiperparámetros --------------------------------------
# Fase 1 (cambios): LR 1e-5 (antes 2e-5), warmup 0.03 (antes 0.0/constante).
# Igual que tu run real: bsz_per_gpu=4, grad_accum=120, seq_len=4096 -> efectivo 3840.
LR="${LR:-1e-5}"
WARMUP="${WARMUP:-0.03}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"        # ya lo tenías vía DeepSpeed; se mantiene en 1.0
EPOCHS="${EPOCHS:-3}"
BSZ_PER_GPU="${BSZ_PER_GPU:-4}"      # <- corregido (antes propuse 16 = OOM a 4096)
GRAD_ACCUM="${GRAD_ACCUM:-120}"      # 4 * 8 * 120 = 3840
MAX_SEQ_LEN="${MAX_SEQ_LEN:-2048}"
SEED="${SEED:-42}"
# 'auto' toma la plantilla del tokenizer y ABORTA si no hay (deliberado: evita un
# fallback silencioso). Qwen3.5 la trae, asi que auto == chatml aqui.
PROMPT_STYLE="${PROMPT_STYLE:-auto}"
# markdown = formato historico (## Thinking / ## Final Response dentro del
# content, canal <think> vacio). native = el razonamiento va DENTRO del canal
# <think> de Qwen. Default markdown para no cambiar nada de lo ya corrido.
RESPONSE_FORMAT="${RESPONSE_FORMAT:-markdown}"
case "$RESPONSE_FORMAT" in markdown|native) ;; *)
  echo "ERROR: RESPONSE_FORMAT debe ser markdown o native (recibi $RESPONSE_FORMAT)" >&2; exit 1;; esac
MAX_SAMPLES="${MAX_SAMPLES:-0}"
SAVE_EVERY="${SAVE_EVERY:-500}"
MAX_CKPTS="${MAX_CKPTS:-3}"

# ---- Modo smoke -------------------------------------------
# Antes este lanzador NO tenia bloque SMOKE, asi que un SMOKE=1 heredado se
# ignoraba en silencio y "el smoke" entrenaba el modelo ENTERO (le paso a
# higia_llama3.1_8b_v4_1ep el 2026-08-12: entreno dos veces, 2h16 de mas).
if [ "${SMOKE:-0}" = "1" ]; then
  EXPERIMENT_NAME="${EXPERIMENT_NAME}_smoke"
  MAX_SAMPLES="${SMOKE_SAMPLES:-960}"
  GRAD_ACCUM=2
  SAVE_EVERY=20
  MAX_CKPTS=2
  EPOCHS=1
  echo ">>> MODO SMOKE: $MAX_SAMPLES muestras, guarda ckpt cada $SAVE_EVERY steps"
fi

echo "=============================================="
echo " Experimento : $EXPERIMENT_NAME"
echo " Modelo      : $MODEL_PATH"
echo " Datos       : $DATA_PATH"
echo " HF_HOME     : $HF_HOME"
echo " Ckpts       : $OUTPUT_DIR   (en /data)"
echo " LR/warmup   : $LR / $WARMUP   grad_clip=$GRAD_CLIP"
echo " Batch efec. : $((BSZ_PER_GPU * 8 * GRAD_ACCUM))  (bsz/gpu=$BSZ_PER_GPU x 8 x accum=$GRAD_ACCUM)"
echo " Seq len     : $MAX_SEQ_LEN"
echo " Formato resp. : $RESPONSE_FORMAT"
echo "=============================================="

# Chequeos rápidos (doc Brev): GPUs libres y / con espacio.
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv || true
df -h / || true

# ============================================================
# [FIX] Config accelerate INLINE (no deepspeed_config_file).
# Usar un archivo DeepSpeed aparte + variables de accelerate (mixed_precision,
# gradient_accumulation_steps, ...) da:
#   ValueError: When using `deepspeed_config_file`, the following ... will be ignored
# Solución (como tu train_a100.sh original): bloque deepspeed_config inline.
# Lo generamos aquí para que GRAD_ACCUM/GRAD_CLIP queden SIEMPRE en sync con el run.
# ============================================================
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
echo "Config accelerate generada: $ACCEL_CFG (accum=$GRAD_ACCUM, clip=$GRAD_CLIP)"

# --wandb_online iba HARDCODEADO y reventaba con
#   wandb.errors.UsageError: No API key configured
# cuando WANDB_MODE=offline y no hay WANDB_API_KEY (mato la corrida de
# higia_qwen3.5_9b_v1_canon_1ep el 2026-08-11). Ahora se respeta WANDB_MODE,
# como ya hacian run_qwen_top20.sh y run_llama_sft.sh.
WANDB_FLAG=()
[ "$WANDB_MODE" = "online" ] && WANDB_FLAG=(--wandb_online)

accelerate launch \
  --config_file "$ACCEL_CFG" \
  --num_processes 8 \
  "$TRAINER" \
    --experiment_name "$EXPERIMENT_NAME" \
    --model_path "$MODEL_PATH" \
    --data_path "$DATA_PATH" \
    --prompt_style "$PROMPT_STYLE" \
    --response_format "$RESPONSE_FORMAT" \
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

# Reanudar tras caída: añade
#   --resume_from "$OUTPUT_DIR/$EXPERIMENT_NAME/checkpoint-<epoch>-<global_step>"