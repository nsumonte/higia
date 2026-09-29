#!/usr/bin/env bash
# Cola de fiteos de J-lens. Sigue el idioma de shared/uq/run_queue_*.sh:
# trabajos secuenciales (cada uno toma las 8 GPUs), **salta los que ya tienen
# su lente en disco**, y sobrevive al cierre de la terminal.
#
#   cd ~/higia && source ~/higia-uq/.venv/bin/activate
#   nohup bash shared/jlens/run_queue_lenses.sh > shared/jlens/logs/cola_$(date +%F_%H%M).log 2>&1 &
#
# Se puede lanzar con otro fiteo ya corriendo: espera a que termine antes de
# empezar el primer trabajo. Para re-hacer una lente, borra su .pt y relanza.
set -uo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
JLENS_DIR="${PROJECT_DIR}/shared/jlens"
CORPUS_DIR="${CORPUS_DIR:-/data/jlens/corpus}"
LOG_DIR="${LOG_DIR:-${JLENS_DIR}/logs}"

# TAG | CORPUS | MODEL_PATH | MODEL_SLUG
TRABAJOS=(
  "es_med|${CORPUS_DIR}/fit_es_medico_100.json|Qwen/Qwen3.5-9B|qwen35-9b_BASE"
  "en_wiki|${CORPUS_DIR}/fit_en_wikitext_100.json|Qwen/Qwen3.5-9B|qwen35-9b_BASE"
  # Mismo modelo, mismo n, mismo max_seq_len que es_med: la UNICA variable que
  # cambia es la plantilla de chat. Responde si una lente de prosa sirve para
  # leer sobre los prompts chatml del harness de MCQ.
  "chatml_mcq|${CORPUS_DIR}/fit_chatml_mcq_100.json|Qwen/Qwen3.5-9B|qwen35-9b_BASE"

  # Fase 2 — checkpoints fineteados, todos con el MISMO corpus y n=100 para que
  # la comparacion contra el BASE sea de manzanas con manzanas (comparar contra
  # `lens_es_med_n100.pt`, no contra la de 300). Pesos locales, sin descargar.
  "es_med|${CORPUS_DIR}/fit_es_medico_100.json|${PROJECT_DIR}/models/qwen35-9b_v4_1ep/ckpt|qwen35-9b_v4_1ep"
  "es_med|${CORPUS_DIR}/fit_es_medico_100.json|${PROJECT_DIR}/models/qwen35-9b_v4_top25_1ep/ckpt|qwen35-9b_v4_top25_1ep"
  "es_med|${CORPUS_DIR}/fit_es_medico_100.json|${PROJECT_DIR}/models/qwen35-9b_v4_3ep/ckpt|qwen35-9b_v4_3ep"

  # Diseno 2x2 idioma x dominio. Con es_med y en_wiki ya fiteadas, estas dos
  # cierran el cuadrado: es_wiki aisla el IDIOMA a dominio fijo (vs en_wiki) y
  # el DOMINIO a idioma fijo (vs es_med).
  "es_wiki|${CORPUS_DIR}/fit_es_wiki_100.json|Qwen/Qwen3.5-9B|qwen35-9b_BASE"
  "en_med|${CORPUS_DIR}/fit_en_med_100.json|Qwen/Qwen3.5-9B|qwen35-9b_BASE"

  # Serie de dosis-respuesta del SFT parcial. Con top10 (3 capas), top25 (8) y
  # top50 (16) se puede comprobar la prediccion fuerte: que el punto de cruce
  # del perfil de cambio siga al limite de congelamiento.
  "es_med|${CORPUS_DIR}/fit_es_medico_100.json|/data/higia_train/ckpts/higia_qwen3.5_9b_v4_top10_1ep/checkpoint-0-3732/tfmr|qwen35-9b_v4_top10_1ep"
  "es_med|${CORPUS_DIR}/fit_es_medico_100.json|/data/higia_train/ckpts/higia_qwen3.5_9b_v4_top50_1ep/checkpoint-0-3732/tfmr|qwen35-9b_v4_top50_1ep"
)

mkdir -p "${LOG_DIR}"

# Espera a que no haya ningun fiteo en curso (propio o de otra sesion). Incluye
# merge_lens.py: la validacion post-merge carga el modelo en GPU 0, y arrancar
# 8 shards encima dejaria esa GPU con ~67 GB.
esperar_gpus_libres() {
  local esperado=0
  while pgrep -f "shared/jlens/(fit|merge)_lens.py" >/dev/null; do
    if (( esperado == 0 )); then
      echo "[cola] hay un fiteo en curso; esperando..."
      esperado=1
    fi
    sleep 60
  done
  (( esperado == 1 )) && echo "[cola] GPUs libres, sigo"
  return 0
}

echo "[cola] $(date +%F\ %T) — ${#TRABAJOS[@]} trabajos"
FALLOS=0
for trabajo in "${TRABAJOS[@]}"; do
  IFS='|' read -r TAG CORPUS MODEL_PATH MODEL_SLUG <<< "${trabajo}"
  OUT_LENS="${PROJECT_DIR}/models/${MODEL_SLUG}/interp/jlens/lens_${TAG}.pt"

  if [[ -f "${OUT_LENS}" ]]; then
    echo "[cola] SALTO ${MODEL_SLUG}/${TAG}: ya existe ${OUT_LENS}"
    continue
  fi
  if [[ ! -f "${CORPUS}" ]]; then
    echo "[cola] SALTO ${MODEL_SLUG}/${TAG}: falta el corpus ${CORPUS}" >&2
    FALLOS=$((FALLOS+1))
    continue
  fi

  esperar_gpus_libres
  # Re-chequeo obligatorio: si lo que estabamos esperando era justamente este
  # trabajo (lanzado a mano antes de la cola), su lente ya existe y refitear
  # seria una hora de GPU tirada.
  if [[ -f "${OUT_LENS}" ]]; then
    echo "[cola] SALTO ${MODEL_SLUG}/${TAG}: aparecio ${OUT_LENS} mientras esperaba"
    continue
  fi

  LOG="${LOG_DIR}/jlens_${MODEL_SLUG}_${TAG}_$(date +%F_%H%M).log"
  echo "[cola] $(date +%F\ %T) INICIO ${MODEL_SLUG}/${TAG} -> ${LOG}"
  if MODEL_PATH="${MODEL_PATH}" MODEL_SLUG="${MODEL_SLUG}" \
     CORPUS="${CORPUS}" TAG="${TAG}" \
     bash "${JLENS_DIR}/run_fit_lens.sh" > "${LOG}" 2>&1; then
    echo "[cola] $(date +%F\ %T) OK ${MODEL_SLUG}/${TAG}"
  else
    echo "[cola] $(date +%F\ %T) FALLO ${MODEL_SLUG}/${TAG} (ver ${LOG})" >&2
    FALLOS=$((FALLOS+1))
  fi
done

echo "[cola] $(date +%F\ %T) — terminado, ${FALLOS} fallo(s)"
exit $(( FALLOS > 0 ))
