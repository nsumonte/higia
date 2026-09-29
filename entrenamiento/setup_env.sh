#!/usr/bin/env bash
# ============================================================
#  Higia — setup del entorno en Brev (Qwen3.5-9B)
#  Servidor: brev-3o99re0ja (8x A100-80GB, driver 580 -> torch cu124)
#  Ejecutar UNA vez tras crear la carpeta del proyecto.
# ============================================================
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/higia_qwen_v3}"
cd "$PROJECT_DIR"

echo ">> Creando entorno virtual (.venv)"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools

echo ">> torch build cu124 (compatible con driver 580)"
pip install torch --index-url https://download.pytorch.org/whl/cu124

echo ">> Dependencias base"
pip install -r requirements.txt

echo ">> transformers DESDE FUENTE (obligatorio para qwen3_5)"
# El release estable da 'KeyError qwen3_5'. Tu train_a100.sh instalaba el estable
# -> habría fallado con Qwen. Aquí se instala desde main.
pip install "git+https://github.com/huggingface/transformers.git"

echo ">> Persistir HF_HOME=/data/hf_cache en el venv (NO usar / que es de 193G)"
if ! grep -q "HF_HOME=/data/hf_cache" .venv/bin/activate; then
  echo 'export HF_HOME=/data/hf_cache' >> .venv/bin/activate
fi
export HF_HOME=/data/hf_cache
mkdir -p /data/hf_cache || echo "  (aviso) no pude crear /data/hf_cache; créalo con permisos)"

echo ">> Verificación"
python -c "import transformers,torch,numpy; print('transformers',transformers.__version__,'| torch',torch.__version__,'| numpy',numpy.__version__)"
python - <<'PY'
import torch
print("CUDA:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
PY

echo ""
echo "Recuerda (rota las keys que quedaron expuestas en el .sh viejo):"
echo "  export HF_TOKEN=hf_xxxxx"
echo "  export WANDB_API_KEY=xxxxx"
echo ""
echo "Luego:"
echo "  source .venv/bin/activate"
echo "  # coloca el dataset en data/ (o deja MODEL_PATH bajando a /data/hf_cache)"
echo "  nohup bash scripts/run_qwen_sft.sh > train_runA.log 2>&1 &"
echo "  sleep 10 && head -20 train_runA.log"
