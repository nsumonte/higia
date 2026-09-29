#!/usr/bin/env bash
# ============================================================
#  crear_entorno.sh — venv de ENTRENAMIENTO para GRPO, en /data.
#
#  Ninguno de los venv que ya existen sirve, y no se tocan:
#    eunacom_eval/.venv   vllm 0.21 + transformers 5.8   · sin trl, sin deepspeed
#    ~/.venv              vllm 0.28 + transformers 5.16   · sin trl, sin deepspeed
#    higia_qwen_v3/.venv  deepspeed 0.19 + wandb          · sin trl, sin vllm
#
#  Se crea uno nuevo en /data (16 T libres). NO en `/`: tiene 193 G al 79 % y
#  torch+vllm son ~10 G. La cache de pip tambien va a /data por lo mismo.
#
#  ORDEN DE INSTALACION, y no es arbitrario:
#    1. vllm    arrastra la version de torch correcta; instalarlo primero evita
#               que pip reinstale torch tres veces
#    2. deepspeed
#    3. trl
#    4. transformers DESDE SOURCE, EL ULTIMO. El release estable falla con
#       `KeyError: qwen3_5`, y va al final para que gane a la version que
#       hayan pinneado trl o vllm.
#
#  Uso:  nohup bash grpo/crear_entorno.sh > /data/grpo/logs/entorno.log 2>&1 &
# ============================================================
set -euo pipefail
VENV=/data/grpo/venv
export PIP_CACHE_DIR=/data/grpo/.pipcache
export HF_HOME=/data/hf_cache
mkdir -p "$PIP_CACHE_DIR" /data/grpo/logs

libre=$(df --output=avail -BG /data | tail -1 | tr -dc '0-9')
[ "${libre:-0}" -lt 40 ] && { echo "✗ solo ${libre}G libres en /data" >&2; exit 1; }

if [ -d "$VENV" ]; then
  echo ">>> $VENV ya existe; se reutiliza (pip saltara lo ya instalado)"
else
  echo ">>> creando $VENV"
  python3.12 -m venv "$VENV" || python3 -m venv "$VENV"
fi
P="$VENV/bin/python"
$P -m pip install -q --upgrade pip setuptools wheel

echo ">>> [1/4] vllm (arrastra torch)"
$P -m pip install "vllm==0.27.1"   # TOPE de TRL 1.12; ver NOTA DE VERSIONES
echo ">>> [2/4] deepspeed"
$P -m pip install deepspeed
echo ">>> [3/4] trl + accelerate + wandb"
$P -m pip install trl accelerate wandb datasets
# flash-linear-attention NO es opcional para Qwen3.5. Es una arquitectura
# hibrida con capas de atencion lineal (gated delta rule); sin `fla`,
# transformers cae a una implementacion PyTorch de referencia que avisa
# "This is correct but much slower" en un WARNING que se pierde entre miles de
# lineas de log. Medido: con el fallback, UN paso del optimizer no termino en
# 14 minutos (400 pasos = >90 h, con dos runs por delante). No es una
# optimizacion, es la diferencia entre viable e inviable.
echo ">>> [3.5/4] flash-linear-attention (OBLIGATORIO para Qwen3.5)"
$P -m pip install flash-linear-attention

echo ">>> [4/4] transformers DESDE SOURCE (el release estable rompe con qwen3_5)"
$P -m pip install --upgrade --force-reinstall --no-deps \
  "git+https://github.com/huggingface/transformers.git"

echo ""
echo "=== verificacion ==="
$P - <<'EOF'
import importlib.metadata as m
falta=[]
for p in ["torch","transformers","trl","vllm","deepspeed","accelerate","datasets","wandb","flash-linear-attention"]:
    try: print(f"  {p:14s} {m.version(p)}")
    except Exception: print(f"  {p:14s} AUSENTE"); falta.append(p)
if falta: raise SystemExit(f"✗ faltan: {falta}")
import torch; print(f"  CUDA disponible: {torch.cuda.is_available()}  GPUs: {torch.cuda.device_count()}")
# El import que de verdad importa: el fallo de la primera vez (vllm 0.28 con
# TRL 1.12) NO aparecia importando GRPOConfig, solo al importar el TRAINER,
# que es lo que arrastra vllm.distributed.weight_transfer.
from trl import GRPOTrainer
print("  ✓ GRPOTrainer importa (arrastra vllm.distributed)")
from fla.ops.gated_delta_rule import chunk_gated_delta_rule   # noqa
print("  ✓ flash-linear-attention: chunk_gated_delta_rule nativo")
import vllm, trl
print(f"  vllm {vllm.__version__} · trl {trl.__version__}  (TRL exige vllm<=0.27.1)")

# la razon de instalar transformers desde source
from transformers import AutoConfig
c=AutoConfig.from_pretrained("/data/higia_train/vllm/control")
print(f"  ✓ AutoConfig sobre el checkpoint: {c.model_type}")
# los estabilizadores DAPO que run_grpo.py exige
import dataclasses
from trl import GRPOConfig
campos={f.name for f in dataclasses.fields(GRPOConfig)}
for k in ["epsilon_high","beta","loss_type","importance_sampling_level",
          "vllm_importance_sampling_correction","vllm_mode",
          "mask_truncated_completions","num_generations"]:
    print(f"  {'✓' if k in campos else '✗'} GRPOConfig.{k}")
EOF
echo "FIN_ENTORNO"

# ============================================================
#  NOTA DE VERSIONES — leer antes de tocar nada de aqui.
#
#  TRL declara su dependencia de vLLM como un EXTRA:
#      vllm<=0.27.1,>=0.19.0 ; extra == "vllm"
#  o sea que `pip install trl` NO la impone. La primera version de este script
#  fijaba vllm==0.28.0 primero, pip lo dejo estar, y todo parecio instalarse
#  bien: import trl funcionaba, GRPOConfig tenia sus 189 campos, el dry-run
#  pasaba. Reventó al arrancar los 8 procesos de entrenamiento, en
#      from vllm.distributed.weight_transfer.nccl_engine import
#          NCCLTrainerSendWeightsArgs        # <- no existe en 0.28
#
#  Por eso vllm va PINNEADO a 0.27.1 y la verificacion de abajo importa
#  GRPOTrainer de verdad, no solo GRPOConfig: el fallo vivia en el import del
#  trainer, que es justo lo que la comprobacion anterior no tocaba.
# ============================================================
