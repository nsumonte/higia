#!/bin/bash
# ================================================================
# setup.sh — entorno reproducible (correr desde la raíz del repo).
#   1) .venv   2) torch (CUDA) + requirements   3) login HF
#   4) parche idempotente a scripts/logit_lens_v2.py   5) sanity checks
#
#   export HF_TOKEN=hf_xxx ; bash setup.sh
#   CUDA distinto:  TORCH_CUDA=cu118 bash setup.sh
# ================================================================
set -euo pipefail
PYTHON="${PYTHON:-python3}"
TORCH_CUDA="${TORCH_CUDA:-cu121}"

echo ">>> [1/5] .venv"
$PYTHON -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -U pip wheel

echo ">>> [2/5] torch ($TORCH_CUDA) + dependencias"
pip install torch --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"
pip install -r requirements.txt

echo ">>> [3/5] login Hugging Face"
if [ -n "${HF_TOKEN:-}" ]; then
  huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential || true
  if ! grep -q "export HF_TOKEN" .venv/bin/activate; then
    { echo ""; echo "export HF_TOKEN=$HF_TOKEN"; echo "export HF_HUB_ENABLE_HF_TRANSFER=1"; } >> .venv/bin/activate
  fi
  echo "  HF_TOKEN configurado y persistido en .venv/bin/activate"
else
  echo "  AVISO: \$HF_TOKEN no exportado. 'export HF_TOKEN=...' y re-ejecuta, o 'huggingface-cli login'."
fi

echo ">>> [4/5] parche a scripts/logit_lens_v2.py (idempotente)"
if [ -f scripts/logit_lens_v2.py ]; then
  python tools/apply_patch.py scripts/logit_lens_v2.py
else
  echo "  AVISO: no encuentro scripts/logit_lens_v2.py"
fi

echo ">>> [5/5] sanity checks"
python - <<'PY'
import importlib, torch
for m in ["transformers","accelerate","numpy","pandas","tqdm","huggingface_hub","matplotlib","sklearn"]:
    importlib.import_module(m)
print("  imports OK")
print("  CUDA:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
try:
    import fasttext  # noqa
    print("  fasttext OK")
except Exception as e:
    print("  AVISO fasttext:", e)
PY

echo ""
echo ">>> LISTO. Pon tus datos en data/ (ver data/PON_AQUI_TUS_DATOS.txt) y corre:"
echo "    source .venv/bin/activate"
echo "    N_QUESTIONS=8 SEEDS=2 ONLY=qwen_v1 HF_DATASET_REPO=tu_usuario/higia-uq-pkls bash run_all.sh"
echo "    # completo:  nohup bash run_all.sh > run.log 2>&1 &"
