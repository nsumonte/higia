#!/usr/bin/env bash
# ============================================================
#  eval_grpo.sh — evalua los checkpoints de un run de GRPO contra el arnes.
#
#  Reutiliza tools/eval_vllm.py TAL CUAL: un modelo completo por GPU y las
#  preguntas shardadas round-robin entre las 8, que es el patron del repo. No
#  se reimplementa el protocolo de elicitacion — cualquier cambio en el
#  conjunto de ids de letra rompe la comparabilidad con todo lo ya medido
#  (base 0.8804, control 0.8766, v9 0.8631...).
#
#  DOS NIVELES, porque no todo cuesta lo mismo:
#    ligero  (cada checkpoint)  EUNACOM `original`.  ~1229 generaciones.
#    completo (final + 2 medios) las 6 condiciones + CareQA + PeruMedQA-2022
#                                + held-out multiformato.  ~9500 generaciones.
#
#  Uso:
#    bash grpo/eval_grpo.sh grpo/configs/control.json            # auto
#    bash grpo/eval_grpo.sh grpo/configs/control.json --completo
#    bash grpo/eval_grpo.sh grpo/configs/control.json --ckpt /ruta/checkpoint-200
# ============================================================
set -euo pipefail

CFG="${1:-}"; shift || true
MODO=auto; UNICO=""
while [ $# -gt 0 ]; do
  case "$1" in
    --completo) MODO=completo; shift ;;
    --ligero)   MODO=ligero; shift ;;
    --ckpt)     UNICO="$2"; shift 2 ;;
    *) echo "✗ argumento desconocido: $1" >&2; exit 1 ;;
  esac
done
[ -f "$CFG" ] || { echo "✗ falta la config: $CFG" >&2; exit 1; }

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$RAIZ"
source tools/entorno.sh
export HF_HOME=/data/hf_cache
PY="${PY:-/data/grpo/venv/bin/python}"
leer() { $PY -c "import json;print(json.load(open('$CFG')).get('$1',''))"; }
RUN=$(leer run_name); SALIDA=$(leer salida); POOL=$(leer pool)
OUT="eval_out/grpo/$RUN"; mkdir -p "$OUT"

# --- checkpoints a evaluar ------------------------------------------------
if [ -n "$UNICO" ]; then
  CKPTS="$UNICO"
else
  CKPTS=$(ls -d "$SALIDA/$RUN"/checkpoint-* "$SALIDA/$RUN"/final 2>/dev/null | sort -V || true)
fi
[ -n "$CKPTS" ] || { echo "✗ no hay checkpoints en $SALIDA/$RUN" >&2; exit 1; }
echo ">>> checkpoints: $(echo "$CKPTS" | wc -l)"

# --- condiciones ----------------------------------------------------------
# El prefijo de los prompts depende de la FAMILIA del modelo: los
# `preguntas_*` llevan el ChatML de Qwen y terminan en `<think>`; un Llama
# necesita los suyos (`tools/render_prompts.py --prefijo_salida llama`).
# Medido el 2026-09-17: con los prompts equivocados no falla, MIDE MAL.
PREFIJO="${PREFIJO:-preguntas}"
RF="${RESPONSE_FORMAT:-native}"
LIGERO="prompts/${PREFIJO}_original_formatted.json"
SEIS="prompts/${PREFIJO}_original_formatted.json \
prompts/${PREFIJO}_shuffle_formatted.json \
prompts/${PREFIJO}_paraphrase_formatted.json \
prompts/${PREFIJO}_noto_formatted.json \
prompts/${PREFIJO}_noto_distractor_formatted.json \
prompts/${PREFIJO}_counterfactual_formatted.json"
# --- generalizacion ---------------------------------------------------
# CareQA SALE de aqui: el 76.8 % de sus preguntas esta literalmente dentro de
# HEAD-QA, que es fuente del corpus SFT (BITACORA §GRPO-1.1). Se sigue
# corriendo por continuidad con el historico, pero NO como benchmark limpio.
LIMPIOS="prompts/medqa_es_original_formatted.json prompts/medbullets_es_original_formatted.json prompts/medxpertqa_es_original_formatted.json prompts/peru22_original_formatted.json"
CONTAMINADOS="prompts/careqa_original_formatted.json"
# los que aun no se hayan traducido se omiten en vez de romper la corrida
_L=""; for f in $LIMPIOS; do [ -s "$f" ] && _L="$_L $f"; done; LIMPIOS="$_L"

# el held-out multiformato del pool se convierte al formato del arnes
HELDOUT="$POOL"; HELDOUT="${HELDOUT%.jsonl}.heldout.jsonl"
HO_PROMPTS="$OUT/heldout_prompts.json"
if [ -s "$HELDOUT" ]; then
  $PY - "$HELDOUT" "$HO_PROMPTS" <<'EOF'
import json, sys
rs = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
out = [{"question_id": r["id"], "stem": r["question"], "options": r.get("options"),
        "correct_letter": r["correct"], "prompt": r["prompt"],
        "fact_id": r.get("fact_id"), "task_type": r["task_type"],
        "alias": r.get("alias")} for r in rs]
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False)
print(f"  held-out multiformato: {len(out)} prompts -> {sys.argv[2]}")
EOF
fi

ULTIMO=$(echo "$CKPTS" | tail -1)
N=$(echo "$CKPTS" | wc -l)

for CK in $CKPTS; do
  NOM=$(basename "$CK")
  # ligero para todos; completo para el final y dos intermedios repartidos
  QS="$LIGERO"
  if [ "$MODO" = completo ] || { [ "$MODO" = auto ] && \
     { [ "$CK" = "$ULTIMO" ] || \
       [ "$NOM" = "$(echo "$CKPTS" | sed -n "$((N/3))p" | xargs -r basename)" ] || \
       [ "$NOM" = "$(echo "$CKPTS" | sed -n "$((2*N/3))p" | xargs -r basename)" ]; }; }; then
    QS="$SEIS $LIMPIOS $CONTAMINADOS"
    [ -s "$HO_PROMPTS" ] && QS="$QS $HO_PROMPTS"
  fi

  echo ""; echo ">>> $NOM  ·  $(echo $QS | wc -w) condiciones"
  # vLLM necesita el directorio de pesos plano; los ckpts del trainer lo traen
  MODELO="$CK"; [ -d "$CK/tfmr" ] && MODELO="$CK/tfmr"

  for g in 0 1 2 3 4 5 6 7; do
    OS=""
    for f in $QS; do
      s=$(basename "$f" | sed -e 's/_original_formatted.json//' -e 's/_formatted.json//' -e 's/.json//')
      OS="$OS $OUT/${NOM}__${s}.s${g}.jsonl"
    done
    CUDA_VISIBLE_DEVICES=$g $PY tools/eval_vllm.py --repo "$MODELO" --response_format "$RF" \
      --questions $QS --out $OS --shard "$g/8" --max_new 4096 \
      > "$OUT/${NOM}_s${g}.log" 2>&1 &
  done
  wait

  for f in $QS; do
    s=$(basename "$f" | sed -e 's/_original_formatted.json//' -e 's/_formatted.json//' -e 's/.json//')
    # un shard vacio es el fallo silencioso clasico: se comprueba, no se asume
    for g in 0 1 2 3 4 5 6 7; do
      [ -s "$OUT/${NOM}__${s}.s${g}.jsonl" ] || {
        echo "✗ shard $g de $s vacio — mira $OUT/${NOM}_s${g}.log" >&2; exit 1; }
    done
    cat "$OUT/${NOM}__${s}".s?.jsonl > "$OUT/${NOM}__${s}.jsonl"
    rm -f "$OUT/${NOM}__${s}".s?.jsonl
  done
done

# --- analisis sin GPU -----------------------------------------------------
echo ""; echo "============================================================"
echo " analisis  ·  $RUN"
echo "============================================================"
$PY tools/calibracion.py "$OUT"/*__${PREFIJO}.jsonl 2>/dev/null || true
$PY grpo/eval_grpo.py --auroc "$OUT"/*__${PREFIJO}.jsonl || true
for f in "$OUT"/*__heldout_prompts.jsonl; do
  [ -s "$f" ] && $PY grpo/eval_grpo.py --consistencia "$f" || true
done
$PY grpo/eval_grpo.py --riesgo "$OUT/$(basename "$ULTIMO")__${PREFIJO}.jsonl" || true

echo ""
echo "· las 6 condiciones: compara contra base / control / v9 con"
echo "    python3 tools/resumen_variantes.py   (si aplica)"
echo "· Varas de generalizacion LIMPIAS: MedQA-es, Medbullets-es, MedXpertQA-es,"
echo "  PeruMedQA-2022. Todas verificadas con 0 solapes contra el corpus."
echo "· CareQA NO es limpio: 76.8 % esta dentro de HEAD-QA (BITACORA §GRPO-1.1)."
echo "  Se mide por continuidad historica; NO se lee como generalizacion."
echo "· Los traducidos conservan 82 % (MedQA), 78 % (MedXpertQA) y 75 %"
echo "  (Medbullets) de sus items: el resto no paso la validacion de fidelidad."
echo "  Eso es un SESGO DE SELECCION hacia lo que se traduce limpio, y los"
echo "  numeros absolutos no son comparables con los publicados en ingles."
echo "FIN_EVAL_${RUN}"
