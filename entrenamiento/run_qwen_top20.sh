#!/usr/bin/env bash
# ============================================================
#  Higia — SFT PARCIAL Qwen3.5-9B  |  solo el top 20% de capas
#  8xA100-80GB, DeepSpeed via accelerate (config inline)
#  Brev: brev-3o99re0ja
# ============================================================
set -euo pipefail

# La raiz del proyecto se deduce de la UBICACION de este script, no del entorno.
# Antes se usaba ${PROJECT_DIR:-...} y eso rompia si venias de otro proyecto con
# PROJECT_DIR ya exportado (p.ej. higia_qwen_v3): el lanzador buscaba el trainer
# en la carpeta equivocada. Para mover la carpeta, usa HIGIA_TOP20_DIR.
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_DEFAULT_DIR="$(dirname "$_SCRIPT_DIR")"
if [ -n "${PROJECT_DIR:-}" ] && [ "${PROJECT_DIR}" != "$_DEFAULT_DIR" ]; then
  echo "AVISO: PROJECT_DIR viene del entorno ($PROJECT_DIR) y se IGNORA."
  echo "       Usando la ubicacion real de este script: $_DEFAULT_DIR"
  echo "       (si quieres otra carpeta, exporta HIGIA_TOP20_DIR)"
fi
PROJECT_DIR="${HIGIA_TOP20_DIR:-$_DEFAULT_DIR}"
cd "$PROJECT_DIR"

# Reutilizamos el venv de higia_qwen_v3: ya tiene transformers desde fuente
# (el estable falla con KeyError qwen3_5). No creamos uno nuevo.
VENV="${VENV:-$HOME/higia_qwen_v3/.venv}"
if [ -f "$VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
else
  echo "ERROR: no encontre el venv en $VENV"
  echo "       pasa VENV=/ruta/al/venv o crea uno con transformers desde fuente."
  exit 1
fi

TRAINER="$PROJECT_DIR/train/SFT_stage1_partial.py"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-9B}"
DATA_PATH="${DATA_PATH:-}"

TRAIN_TOP_FRAC="${TRAIN_TOP_FRAC:-0.2}"
TRAIN_LM_HEAD="${TRAIN_LM_HEAD:-1}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-higia_qwen3.5_9b_v4_top20_1ep}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/higia_train/ckpts}"
LOG_DIR="${LOG_DIR:-$PROJECT_DIR/train_logs}"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR" "$PROJECT_DIR/configs"

export HF_HOME="${HF_HOME:-/data/hf_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export WANDB_PROJECT="${WANDB_PROJECT:-higia-qwen}"
export WANDB_DIR="${WANDB_DIR:-$LOG_DIR}"
export WANDB_MODE="${WANDB_MODE:-offline}"

# ---- Hiperparametros --------------------------------------
# LR mas alto que el full SFT (1e-5): con solo ~20% de params entrenables, 1e-5
# mueve el modelo muy poco. Ver README: esto introduce un confound respecto al
# run v4 de 1 epoca. Para la ablacion estricta usa LR=1e-5.
LR="${LR:-3e-5}"
WARMUP="${WARMUP:-0.03}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
EPOCHS="${EPOCHS:-1}"
BSZ_PER_GPU="${BSZ_PER_GPU:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-120}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-2048}"
# 0.01 y no 0.1: un decay alto empuja CONTRA la memorizacion de hechos, que es
# justo el objetivo del componente de conocimiento (PubMed).
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
SEED="${SEED:-42}"
PROMPT_STYLE="${PROMPT_STYLE:-auto}"
# markdown = formato historico (## Thinking / ## Final Response dentro del content,
# canal <think> vacio). native = el razonamiento va DENTRO del canal <think> de
# Qwen. El default es markdown para no cambiar el comportamiento de nada de lo ya
# corrido; el run de 3 epocas usa native.
RESPONSE_FORMAT="${RESPONSE_FORMAT:-markdown}"
SAVE_EVERY="${SAVE_EVERY:-500}"
MAX_CKPTS="${MAX_CKPTS:-3}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
# GRAD_CKPT=0 desactiva el gradient checkpointing. Con el 75-80% de las capas
# congeladas no se guardan activaciones de esas capas, asi que puede caber y es
# bastante mas rapido. Pruebalo en el smoke antes del run largo.
GRAD_CKPT="${GRAD_CKPT:-1}"

# ZeRO 3 por defecto: es la rama de guardado que ya tienes probada (safetensors
# manual). ZERO_STAGE=2 es mas rapido con params congelados porque evita el
# all-gather de parametros, pero usa la rama save_pretrained que aun no probaste
# en este pipeline -> si la usas, valida el smoke con tools/verify_ckpt.py.
ZERO_STAGE="${ZERO_STAGE:-3}"

# ---- Modo smoke -------------------------------------------
# SMOKE=1 -> run corto que ADEMAS fuerza un guardado de checkpoint, para
# validar la ruta de save antes de quemar horas.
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

[ -f "$TRAINER" ] || fail "no existe el trainer parcheado: $TRAINER
       Corre primero:
         python tools/apply_partial_patch.py \\
           --src \$HOME/higia_qwen_v3/train/SFT_stage1_v3.py \\
           --dst train/SFT_stage1_partial.py"

grep -q -- "--train_top_frac" "$TRAINER" \
  || fail "el trainer no tiene el flag --train_top_frac: el parche no se aplico.
       Re-corre tools/apply_partial_patch.py"

grep -q "use_reentrant" "$TRAINER" \
  || fail "falta el fix use_reentrant=False en el trainer. Sin eso el backward
       revienta con capas congeladas. Re-corre el patcher."

grep -q "if p.requires_grad" "$TRAINER" \
  || fail "falta el filtro del optimizer. Re-corre el patcher."

case "$RESPONSE_FORMAT" in markdown|native) ;; *) fail "RESPONSE_FORMAT debe ser markdown o native (recibi $RESPONSE_FORMAT)";; esac

grep -q -- "--response_format" "$TRAINER" \
  || fail "el trainer no tiene el flag --response_format. Aplica el parche y regenera:
         python3 ~/eunacom_variantes/tools/patch_formato_nativo.py --aplicar
         python3 ~/higia/shared/tools/apply_partial_patch.py --force \\
             --src ~/higia/shared/train/SFT_stage1_v3.py \\
             --dst ~/higia/shared/train/SFT_stage1_partial.py"

grep -q "prompt_style" "$TRAINER" \
  || fail "el trainer parcheado NO tiene prompt_style: parcheaste una version
       vieja. Apunta --src al trainer actual de ~/higia_qwen_v3/train/."

[ -n "$DATA_PATH" ] || fail "DATA_PATH vacio. Exporta la ruta del dataset v4 filtrado, p.ej.:
         export DATA_PATH=\$HOME/higia_qwen_v3/data/<tu_v4>.json
       Candidatos en disco:
$(ls -1 "$HOME"/higia_qwen_v3/data/*.json 2>/dev/null | sed 's/^/         /' || echo '         (no encontre ~/higia_qwen_v3/data/*.json)')"

[ -f "$DATA_PATH" ] || fail "no existe el dataset: $DATA_PATH"

# N_GPU se puede fijar por entorno para dejar GPUs libres. Si se fija, hay que
# exportar CUDA_VISIBLE_DEVICES en consecuencia o accelerate cogeria las
# primeras N igualmente pero el aviso seria enganoso.
N_GPU="${N_GPU:-$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)}"
[ "$N_GPU" -eq 8 ] || echo "AVISO: detecte $N_GPU GPUs (esperaba 8). El batch efectivo cambia."

case "$ZERO_STAGE" in 2|3) ;; *) fail "ZERO_STAGE debe ser 2 o 3 (recibi $ZERO_STAGE)";; esac

# /data con espacio: cada ckpt de 9B pesa ~18GB
AVAIL=$(df -BG --output=avail /data 2>/dev/null | tail -1 | tr -dc '0-9' || echo 999)
[ "${AVAIL:-999}" -ge 60 ] || fail "solo ${AVAIL}G libres en /data; necesitas >=60G para $MAX_CKPTS checkpoints"

echo "=============================================="
echo " Experimento   : $EXPERIMENT_NAME"
echo " Modelo        : $MODEL_PATH"
echo " Datos         : $DATA_PATH"
echo " ENTRENAMIENTO : solo top $(python -c "print(f'{float('"$TRAIN_TOP_FRAC"')*100:.0f}%')") de capas  (lm_head=$TRAIN_LM_HEAD)"
echo " ZeRO stage    : $ZERO_STAGE"
echo " grad ckpt     : $GRAD_CKPT"
echo " LR / warmup   : $LR / $WARMUP    grad_clip=$GRAD_CLIP"
echo " Epocas        : $EPOCHS"
echo " Batch efec.   : $((BSZ_PER_GPU * N_GPU * GRAD_ACCUM))  (bsz/gpu=$BSZ_PER_GPU x $N_GPU x accum=$GRAD_ACCUM)"
echo " Seq len       : $MAX_SEQ_LEN"
echo " Formato resp. : $RESPONSE_FORMAT"
echo " Ckpts         : $OUTPUT_DIR/$EXPERIMENT_NAME"
echo " W&B           : $WANDB_MODE"
echo "=============================================="

nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv || true
df -h /data || true

# ---- Config accelerate INLINE ------------------------------
# Un deepspeed_config_file aparte + variables de accelerate da
#   ValueError: When using `deepspeed_config_file`, ... will be ignored
# Por eso el bloque inline, generado aqui para que GRAD_ACCUM/GRAD_CLIP queden
# siempre en sync con el run.
if [ "$ZERO_STAGE" = "3" ]; then
  Z3_INIT="true"
else
  Z3_INIT="false"
fi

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
  zero3_init_flag: $Z3_INIT
  zero3_save_16bit_model: true
  zero_stage: $ZERO_STAGE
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
echo "Config accelerate: $ACCEL_CFG (zero=$ZERO_STAGE, accum=$GRAD_ACCUM, clip=$GRAD_CLIP)"

WANDB_FLAG=()
if [ "$WANDB_MODE" = "online" ]; then
  WANDB_FLAG=(--wandb_online)
fi

accelerate launch \
  --config_file "$ACCEL_CFG" \
  --num_processes "$N_GPU" \
  "$TRAINER" \
    --experiment_name "$EXPERIMENT_NAME" \
    --model_path "$MODEL_PATH" \
    --data_path "$DATA_PATH" \
    --prompt_style "$PROMPT_STYLE" \
    --response_format "$RESPONSE_FORMAT" \
    --output_dir "$OUTPUT_DIR" \
    --log_dir "$LOG_DIR" \
    --train_top_frac "$TRAIN_TOP_FRAC" \
    --train_lm_head "$TRAIN_LM_HEAD" \
    --grad_ckpt "$GRAD_CKPT" \
    --learning_rate "$LR" \
    --warmup_rates "$WARMUP" \
    --max_grad_norm "$GRAD_CLIP" \
    --n_epochs "$EPOCHS" \
    --train_bsz_per_gpu "$BSZ_PER_GPU" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --max_seq_len "$MAX_SEQ_LEN" \
    --max_samples "$MAX_SAMPLES" \
    --weight_decay "$WEIGHT_DECAY" \
    --save_every "$SAVE_EVERY" \
    --max_ckpts "$MAX_CKPTS" \
    --log_every 10 \
    --seed "$SEED" \
    "${WANDB_FLAG[@]}"

# Reanudar tras caida:
#   --resume_from "$OUTPUT_DIR/$EXPERIMENT_NAME/checkpoint-<epoch>-<global_step>"
