#!/usr/bin/env bash
# ============================================================
#  eval_merges.sh — evalua los merges sobre el subconjunto diagnostico.
#
#  El subconjunto lo arma tools/particion.py: REGRESION + GANANCIA + IMPOSIBLE
#  + una muestra de control de TODOS_OK. La muestra de control NO es opcional:
#  sin ella, un merge que recupera 15 regresiones y rompe 30 preguntas faciles
#  se leeria como una mejora.
#
#  MAX_NEW=4096 para todos, igual que la corrida del base. No cuesta nada en un
#  modelo que emite EOS —la generacion para sola— y evita que un merge tirando
#  hacia el base quede limitado por truncacion en vez de por competencia. Los
#  baselines del subconjunto NO se re-generan: salen por qid de las corridas de
#  1229 que ya existen.
#
#  Uso:  nohup bash tools/eval_merges.sh > logs/eval_merges.log 2>&1 &
#        MERGES="wise50 wise25" bash tools/eval_merges.sh    # solo algunos
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
source ~/higia-uq/.venv/bin/activate
export HF_HOME=/data/hf_cache

OUT=/data/higia_train/merges
MERGES="${MERGES:-wise50 wise25 soupep ties}"
SUBSET="${SUBSET:-dificiles}"

fail() { echo "✗ $*" >&2; exit 1; }
[ -f "prompts/${SUBSET}_original_formatted.json" ] || fail \
  "falta prompts/${SUBSET}_original_formatted.json
  generalo primero:  python3 tools/particion.py --modelos base=... top25=... full=..."
for m in $MERGES; do
  [ -f "$OUT/$m/model.safetensors" ] || fail "falta el merge $OUT/$m"
done

N=$(python3 -c "import json;print(len(json.load(open('prompts/${SUBSET}_original_formatted.json'))))")
echo "==== eval de merges · subconjunto $SUBSET ($N preguntas) · $(date) ===="
echo "     merges: $MERGES"
echo

for m in $MERGES; do
  echo "######################################################################"
  echo "# $m"
  echo "######################################################################"
  RESPONSE_FORMAT=native MAX_NEW=4096 SUBSET="$SUBSET" CONDICIONES=original \
    bash tools/eval_variantes.sh "$m" "$OUT/$m"
  echo
done

echo "==== todos los merges evaluados · $(date) ===="
echo "Analisis:  python3 tools/comparar_merges.py"
