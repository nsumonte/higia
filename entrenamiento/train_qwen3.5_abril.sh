#!/bin/bash
# ================================================================
#  Higia - Full Training on 8x A100 80GB (Brev.dev / OCI)
#  Based on: "Unveiling the Secret Recipe" (Pareja et al., 2024)
#
#  Key recommendations from the paper applied here:
#  1. Large batch size (3840+) → better generalization
#  2. Low learning rate (2e-5) → best performance for Llama
#  3. Constant LR (no cosine decay) → same or better than decay
#  4. No warmup steps → no negative impact on performance
#  5. Stacked training (all data at once) → better than phased
#  6. Adam with beta2=0.95 → better for large batch training
# ================================================================

set -e

echo "================================================================"
echo "  Higia - 8x A100 80GB - Full Training from Scratch"
echo "  Paper: Unveiling the Secret Recipe (Pareja et al., 2024)"
echo "================================================================"
echo ""

# ==================== STEP 1: ENVIRONMENT SETUP ====================
echo "📦 Setting up environment..."

pip install -q --upgrade pip
pip install -q torch torchvision torchaudio
pip install -q transformers accelerate deepspeed wandb jinja2 tqdm numpy safetensors
pip install -q huggingface_hub

echo "✓ Libraries installed"
echo ""

# ==================== STEP 2: TOKENS ====================
export HUGGINGFACE_TOKEN="${TOKEN_POR_ENTORNO}"
export WANDB_API_KEY="${WANDB_KEY_POR_ENTORNO}"

python3 -c "
from huggingface_hub import login
login(token='$HUGGINGFACE_TOKEN')
print('✓ HuggingFace login OK')
"

# ==================== STEP 3: DIRECTORIES ====================
WORK_DIR="$HOME/higia"
mkdir -p $WORK_DIR/{data,ckpts,logs,configs}

export WANDB_DIR=$WORK_DIR/logs
export WANDB_MODE="online"
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "✓ Directories ready"
echo ""

# ==================== STEP 4: CHECK GPUs ====================
echo "🔍 GPU Check:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)
echo ""
echo "✓ $NUM_GPUS GPUs detected"
echo ""

# ==================== STEP 5: VERIFY DATASET ====================
DATASET_PATH="$WORK_DIR/data/merged_medical_datasets_v3.json"
if [ ! -f "$DATASET_PATH" ]; then
    echo "❌ ERROR: Dataset not found at $DATASET_PATH"
    echo "   Please upload merged_medical_datasets_v3.json to $WORK_DIR/data/"
    exit 1
fi
echo "✓ Dataset found: $DATASET_PATH"
DATASET_SIZE=$(python3 -c "import json; print(len(json.load(open('$DATASET_PATH'))))")
echo "  Size: $DATASET_SIZE examples"
echo ""

# ==================== STEP 6: CONFIG ====================
MODEL_PATH="Qwen/Qwen3.5-9B"
EXPERIMENT_NAME="higia_700k_qwen3.5_9b"

# Paper recommendations for Llama-family 8B:
# - Large effective batch: 3840 (paper's "4K" setting)
#   With 8 GPUs: bsz_per_gpu=12, grad_accum=40 → 12*8*40=3840
#   But that's very slow per step. Better: bsz_per_gpu=16, grad_accum=30 → 3840
#   Or even simpler: bsz_per_gpu=20, grad_accum=24 → 3840
#   With A100 80GB we can do much larger micro-batches
TRAIN_BSZ=6
GRAD_ACCUM=80
# Effective batch = 16 * 8 * 30 = 3840

MAX_SEQ_LEN=4096
LEARNING_RATE=2e-5      # Paper: 2e-5 best for Llama/Granite
WEIGHT_DECAY=0.1
WARMUP_RATE=0.0         # Paper: 0 warmup ≥ 25/100 warmup
N_EPOCHS=3
LOG_EVERY=10
SAVE_EVERY=500          # More frequent saves with fewer steps
MAX_CKPTS=5

EFFECTIVE_BSZ=$((TRAIN_BSZ * NUM_GPUS * GRAD_ACCUM))

echo "================================================================"
echo "  TRAINING CONFIGURATION (Paper-Guided)"
echo "================================================================"
echo "Model:           $MODEL_PATH"
echo "Experiment:      $EXPERIMENT_NAME"
echo "Dataset:         $DATASET_SIZE examples"
echo "Seq Length:      $MAX_SEQ_LEN"
echo "Batch per GPU:   $TRAIN_BSZ"
echo "Grad Accum:      $GRAD_ACCUM"
echo "Effective Batch: $EFFECTIVE_BSZ"
echo "Learning Rate:   $LEARNING_RATE (constant, no decay)"
echo "Warmup:          None (paper recommendation)"
echo "Epochs:          $N_EPOCHS"
echo "Strategy:        Stacked (paper recommendation)"
echo "Optimizer:       AdamW (β1=0.9, β2=0.95)"
echo "Save every:      $SAVE_EVERY steps"
echo "DeepSpeed:       ZeRO Stage 3"
echo "================================================================"
echo ""

# Steps estimate
STEPS_PER_EPOCH=$((DATASET_SIZE / EFFECTIVE_BSZ))
TOTAL_STEPS=$((STEPS_PER_EPOCH * N_EPOCHS))
echo "📊 Estimated steps: $STEPS_PER_EPOCH per epoch, $TOTAL_STEPS total"
echo ""

# ==================== STEP 7: DEEPSPEED CONFIG ====================
cat > $WORK_DIR/configs/ds_z3_a100.yaml << 'EOF'
compute_environment: LOCAL_MACHINE
debug: false
deepspeed_config:
  deepspeed_multinode_launcher: standard
  gradient_accumulation_steps: 80
  gradient_clipping: 1.0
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

echo "✓ DeepSpeed config created"
echo ""

# ==================== STEP 8: LAUNCH TRAINING ====================
echo "🚀 Starting training..."
echo "   (run in background with nohup if needed: nohup bash train_a100.sh > train.log 2>&1 &)"
echo ""

cd $WORK_DIR

accelerate launch \
    --config_file $WORK_DIR/configs/ds_z3_a100.yaml \
    --num_processes $NUM_GPUS \
    SFT_stage1_v3.py \
    --model_path "$MODEL_PATH" \
    --data_path "$DATASET_PATH" \
    --max_seq_len $MAX_SEQ_LEN \
    --train_bsz_per_gpu $TRAIN_BSZ \
    --gradient_accumulation_steps $GRAD_ACCUM \
    --learning_rate $LEARNING_RATE \
    --weight_decay $WEIGHT_DECAY \
    --warmup_rates $WARMUP_RATE \
    --n_epochs $N_EPOCHS \
    --log_every $LOG_EVERY \
    --save_every $SAVE_EVERY \
    --max_ckpts $MAX_CKPTS \
    --experiment_name "$EXPERIMENT_NAME" \
    --output_dir "$WORK_DIR/results/qwen3.5-9b/ckpts" \
    --log_dir "$WORK_DIR/results/qwen3.5-9b/logs" \
    --wandb_online

echo ""
echo "✅ Training completed!"
echo "Total time: $((SECONDS/3600))h $((SECONDS%3600/60))m $((SECONDS%60))s"
