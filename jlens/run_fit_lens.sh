#!/usr/bin/env bash
# Fitea un J-lens completo: 1 proceso por GPU sobre shards disjuntos + merge.
#
# Todo se controla por variables de entorno (${VAR:-default}); no editar el
# script, sobreescribir al invocar:
#
#   CORPUS=/data/jlens/corpus/fit_es_medico_100.json TAG=es_med \
#     nohup bash shared/jlens/run_fit_lens.sh > train_logs/jlens_es_med.log 2>&1 &
#
# Los guardias abortan ANTES de tomar las 8 GPUs (convencion del repo).
set -uo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
JLENS_DIR="${PROJECT_DIR}/shared/jlens"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-9B}"
MODEL_SLUG="${MODEL_SLUG:-qwen35-9b_BASE}"
CORPUS="${CORPUS:-/data/jlens/corpus/fit_es_medico_100.json}"
TAG="${TAG:-es_med}"
N_GPUS="${N_GPUS:-8}"
DIM_BATCH="${DIM_BATCH:-16}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-128}"
TARGET_LAYER="${TARGET_LAYER:--1}"
SOURCE_LAYERS="${SOURCE_LAYERS:-all}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-10}"
# Para ampliar una lente ya fiteada: apunta CORPUS a los prompts NUEVOS, deja
# WORK_DIR igual y pon un SHARD_SUFFIX distinto. El merge recoge shards viejos y
# nuevos y la media ponderada da la lente del corpus ampliado sin refitear nada.
SHARD_SUFFIX="${SHARD_SUFFIX:-}"
WORK_DIR="${WORK_DIR:-/data/jlens/${MODEL_SLUG}/${TAG}}"
# Una lente son ~1 GB (31 capas x 4096^2 fp16), asi que vive en /data como los
# pesos, no en / (193 GB y ya al 46%). En models/<slug>/interp/jlens/ queda un
# symlink para que el arbol del proyecto siga siendo navegable.
LENS_STORE="${LENS_STORE:-/data/jlens/lenses/${MODEL_SLUG}}"
OUT_LENS="${OUT_LENS:-${LENS_STORE}/lens_${TAG}.pt}"
LINK_DIR="${LINK_DIR:-${PROJECT_DIR}/models/${MODEL_SLUG}/interp/jlens}"
MIN_DATA_GB="${MIN_DATA_GB:-60}"
export HF_HOME="${HF_HOME:-/data/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

# CRITICO con 1 proceso por GPU: PyTorch abre num_threads = nproc (255 aqui) por
# proceso, asi que 8 procesos son ~2.000 hilos OpenMP sobre 255 cores. Medido con
# shared/jlens/bench_fitting.py: sin esto el pass pasa de 0.65 s a 1.7-3.6 s
# (load average del host > 700, GPUs al 0%), o sea 4x mas lento y con varianza
# enorme entre GPUs. Con esto: 0.65 s/pass uniforme en las 8.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

fail() { echo "ABORTO: $*" >&2; exit 1; }

echo "=== guardias ==="
command -v python >/dev/null || fail "no hay python en PATH"
python -c "import jlens" 2>/dev/null \
  || fail "jlens no importable: activa el venv (source ~/higia-uq/.venv/bin/activate)"
python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null \
  || fail "torch sin CUDA: venv equivocado"
[[ -f "${JLENS_DIR}/fit_lens.py"   ]] || fail "falta ${JLENS_DIR}/fit_lens.py"
[[ -f "${JLENS_DIR}/merge_lens.py" ]] || fail "falta ${JLENS_DIR}/merge_lens.py"
[[ -f "${CORPUS}" ]] || fail "CORPUS no existe: ${CORPUS}"

N_PROMPTS=$(python -c "
import json,sys
d=json.load(open('${CORPUS}'))
assert isinstance(d,list) and d and all(isinstance(x,str) for x in d), 'el corpus debe ser una lista de strings'
print(len(d))") || fail "CORPUS ilegible o con formato incorrecto: ${CORPUS}"
(( N_PROMPTS >= N_GPUS )) || fail "el corpus tiene ${N_PROMPTS} prompts y pides ${N_GPUS} shards"

GPUS_VISTAS=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
(( GPUS_VISTAS >= N_GPUS )) || fail "se ven ${GPUS_VISTAS} GPUs, se piden ${N_GPUS}"

if pgrep -f "shared/jlens/fit_lens.py" >/dev/null; then
  fail "ya hay procesos fit_lens.py corriendo (una GPU por proceso); revisa con pgrep -af fit_lens.py"
fi

DATA_LIBRE_GB=$(df -BG --output=avail /data | tail -1 | tr -dc '0-9')
(( DATA_LIBRE_GB >= MIN_DATA_GB )) \
  || fail "/data tiene ${DATA_LIBRE_GB} GB libres, se piden ${MIN_DATA_GB}"

echo "OK: ${N_PROMPTS} prompts, ${N_GPUS} GPUs, ${DATA_LIBRE_GB} GB libres en /data"
echo
echo "=== configuracion ==="
printf '  %-18s %s\n' MODEL_PATH "${MODEL_PATH}" MODEL_SLUG "${MODEL_SLUG}" \
  CORPUS "${CORPUS}" TAG "${TAG}" N_GPUS "${N_GPUS}" DIM_BATCH "${DIM_BATCH}" \
  SOURCE_LAYERS "${SOURCE_LAYERS}" TARGET_LAYER "${TARGET_LAYER}" \
  MAX_SEQ_LEN "${MAX_SEQ_LEN}" CHECKPOINT_EVERY "${CHECKPOINT_EVERY}" \
  SHARD_SUFFIX "'${SHARD_SUFFIX}'" WORK_DIR "${WORK_DIR}" OUT_LENS "${OUT_LENS}"
echo

mkdir -p "${WORK_DIR}" "$(dirname "${OUT_LENS}")" "${LINK_DIR}"
PIDS=()
for (( g=0; g<N_GPUS; g++ )); do
  CUDA_VISIBLE_DEVICES="${g}" python "${JLENS_DIR}/fit_lens.py" \
      --model_path "${MODEL_PATH}" \
      --corpus "${CORPUS}" \
      --shard "${g}/${N_GPUS}" \
      --out_dir "${WORK_DIR}" \
      --dim_batch "${DIM_BATCH}" \
      --target_layer "${TARGET_LAYER}" \
      --source_layers "${SOURCE_LAYERS}" \
      --max_seq_len "${MAX_SEQ_LEN}" \
      --checkpoint_every "${CHECKPOINT_EVERY}" \
      --shard_suffix "${SHARD_SUFFIX}" \
      > "${WORK_DIR}/shard${SHARD_SUFFIX}${g}.log" 2>&1 &
  PIDS+=($!)
  echo "  GPU ${g} -> shard ${SHARD_SUFFIX}${g}/${N_GPUS}  pid ${PIDS[-1]}  log ${WORK_DIR}/shard${SHARD_SUFFIX}${g}.log"
done

echo
echo "=== esperando ${#PIDS[@]} shards ==="
FALLOS=0
for i in "${!PIDS[@]}"; do
  if wait "${PIDS[$i]}"; then
    echo "  shard ${i} OK"
  else
    echo "  shard ${i} FALLO (ver ${WORK_DIR}/shard${SHARD_SUFFIX}${i}.log)"
    FALLOS=$((FALLOS+1))
  fi
done
(( FALLOS == 0 )) || fail "${FALLOS} shard(s) fallaron; no mergeo una lente incompleta"

echo
echo "=== merge + validacion ==="
python "${JLENS_DIR}/merge_lens.py" \
    --in_dir "${WORK_DIR}" \
    --out "${OUT_LENS}" \
    --model_path "${MODEL_PATH}" \
    --validate || fail "el merge fallo"

# Symlink + copia del resumen en el arbol del proyecto.
mkdir -p "${LINK_DIR}"
ln -sf "${OUT_LENS}" "${LINK_DIR}/$(basename "${OUT_LENS}")"
RESUMEN="${OUT_LENS%.pt}_resumen.json"
[[ -f "${RESUMEN}" ]] && cp -f "${RESUMEN}" "${LINK_DIR}/"

echo
echo "LISTO: ${OUT_LENS}"
echo "       symlink en ${LINK_DIR}/$(basename "${OUT_LENS}")"
