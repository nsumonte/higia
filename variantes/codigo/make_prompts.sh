#!/usr/bin/env bash
# ============================================================
#  make_prompts.sh — genera los prompts de las 6 condiciones
#
#  Dos pasos:
#    1. variantes_a_mcq.py     variantes jsonl -> esquema MCQ del harness
#    2. make_eval_prompts.py   agrega el campo `prompt` renderizado
#
#  El paso 2 usa el renderizador DEL HARNESS a propósito: replica el jinja
#  exacto del entrenamiento. Si el prompt no calza con lo que el modelo vio
#  en SFT, la accuracy cae por desajuste de formato y no por competencia,
#  y el experimento completo queda inservible.
#
#  Uso:
#    bash tools/make_prompts.sh <repo_o_ckpt_del_tokenizer> [estilo]
#
#  Ej:
#    bash tools/make_prompts.sh Qwen/Qwen3.5-9B
#    bash tools/make_prompts.sh /data/higia_train/ckpts/higia_qwen3.5_9b_v4_1ep/checkpoint-0-3732/tfmr
#
#  Los modelos que comparten el tokenizer y el template de Qwen3.5 —incluidos
#  los arms top20/top25— pueden reusar los mismos archivos.
# ============================================================
set -u

# La raíz se deriva de la ubicación del script, NO de un PROJECT_DIR heredado:
# venir desde otro proyecto con la variable puesta hacía cargar rutas ajenas.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAIZ="$(dirname "$SCRIPT_DIR")"

HARNESS_DIR="${HARNESS_DIR:-$HOME/higia/shared/tools}"
VARIANTES="${VARIANTES:-$RAIZ/data/preguntas_eunacom_variantes_v3.jsonl}"
PROMPTS_DIR="${PROMPTS_DIR:-$RAIZ/prompts}"
CONDICIONES="${CONDICIONES:-original shuffle paraphrase noto noto_distractor counterfactual}"

MODELO="${1:-}"
ESTILO="${2:-qwen}"

fail() { echo "✗ $*" >&2; exit 1; }

# ---- guardas: abortar ANTES de hacer trabajo ----
[ -n "$MODELO" ] || fail "falta el repo/checkpoint del tokenizer.
  uso: bash tools/make_prompts.sh <repo_o_ckpt> [qwen|salamandra]"
[ -f "$VARIANTES" ] || fail "no existe el archivo de variantes: $VARIANTES"
[ -f "$HARNESS_DIR/make_eval_prompts.py" ] || \
  fail "no encuentro $HARNESS_DIR/make_eval_prompts.py (ajusta HARNESS_DIR)"
[ -f "$SCRIPT_DIR/variantes_a_mcq.py" ] || fail "no encuentro $SCRIPT_DIR/variantes_a_mcq.py"
python3 -c "import jinja2" 2>/dev/null || \
  fail "falta jinja2 en el venv activo. ¿Activaste el venv?  source ~/higia-uq/.venv/bin/activate"

mkdir -p "$PROMPTS_DIR"

echo "==== prompts de variantes EUNACOM · $(date) ===="
echo "  variantes : $VARIANTES"
echo "  tokenizer : $MODELO  (estilo $ESTILO)"
echo "  salida    : $PROMPTS_DIR"
echo

echo "-- paso 1/2: variantes -> esquema MCQ"
python3 "$SCRIPT_DIR/variantes_a_mcq.py" \
    --in "$VARIANTES" \
    --out_dir "$PROMPTS_DIR" \
    --condiciones $CONDICIONES || fail "falló la conversión a MCQ"

echo
echo "-- paso 2/2: render del prompt con el harness"
for cond in $CONDICIONES; do
  MCQ="$PROMPTS_DIR/mcq_${cond}.json"
  OUT="$PROMPTS_DIR/preguntas_${cond}_formatted.json"
  [ -f "$MCQ" ] || { echo "  ⚠ falta $MCQ, se salta $cond"; continue; }
  python3 "$HARNESS_DIR/make_eval_prompts.py" \
      --in "$MCQ" --out "$OUT" --style "$ESTILO" --model "$MODELO" \
      > "$PROMPTS_DIR/.render_${cond}.log" 2>&1 \
    || { echo "  ✗ $cond — revisa $PROMPTS_DIR/.render_${cond}.log"; continue; }
  n=$(python3 -c "import json;print(len(json.load(open('$OUT'))))")
  echo "  ✓ ${cond}: $n prompts -> $OUT"
done

echo
echo "-- ejemplo del prompt generado (condición counterfactual) --"
python3 - "$PROMPTS_DIR/preguntas_counterfactual_formatted.json" << 'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(d[0]["prompt"])
print(f"... clave: {d[0]['correct_letter']}")
PY

echo
echo "==== listo · $(date) ===="
