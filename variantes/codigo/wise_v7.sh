#!/usr/bin/env bash
# WiSE-FT sobre v7: theta = alpha*base + (1-alpha)*v7, alpha en {0.3,0.5,0.7}.
#
# El analisis de flips consistentes (>=4/5 semillas) dio 10 regresiones y 2
# ganancias repartidas uniformemente por especialidad: drift generico difuso,
# no daño concentrado. La interpolacion es el remedio directo del drift.
#
# Aviso: sobre v4-full ya se probo y NO alcanzo al base (0.8350 vs 0.8836).
# Pero aquel partia 10 puntos abajo; v7 parte de 1.1, un escenario muy
# distinto.
#
# Dos pasos por alpha: merge_ckpts (produce las 427 claves `model.*`) y luego
# ckpt_para_vllm (las remapea a la forma multimodal que vLLM sabe cargar).
set -u
cd /home/nvidia/eunacom_variantes
source ~/higia-uq/.venv/bin/activate
export HF_HOME=/data/hf_cache HF_HUB_OFFLINE=1
BASE=$(ls -d /data/hf_cache/hub/models--Qwen--Qwen3.5-9B/snapshots/*/ | head -1)
V7=/data/higia_train/ckpts/higia_qwen3.5_9b_v7_top25_2ep_native/checkpoint-1-11026/tfmr
[ -d "$V7" ] || { echo "✗ no existe $V7"; exit 1; }

for A in 0.3 0.5 0.7; do
  B=$(python3 -c "print(1-$A)")
  N="wise${A/./}"
  echo; echo "### alpha=$A  ($A base + $B v7) -> $N"
  python3 tools/merge_ckpts.py --metodo promedio \
      --modelos "$BASE:$A" "$V7:$B" --donante "$V7" \
      --salida "/data/higia_train/merges/$N" --force 2>&1 | tail -3 || exit 1
  python3 tools/ckpt_para_vllm.py --ckpt "/data/higia_train/merges/$N" \
      --salida "/data/higia_train/vllm/$N" --force 2>&1 | tail -2 || exit 1
done
echo; echo "==== merges listos · $(date) ===="
df -h /data | tail -1
