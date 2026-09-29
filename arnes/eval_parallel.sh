#!/usr/bin/env bash
# ============================================================
#  Evaluación DATA-PARALLEL: 1 modelo completo por GPU, cada GPU procesa
#  una porción (shard) del dataset EN PARALELO. Al final junta todo y
#  calcula la accuracy total.
#
#  Uso:
#    cd ~/higia-uq && source .venv/bin/activate && export HF_TOKEN=hf_xxxxx
#    bash tools/eval_parallel.sh <nombre> <repo> <questions_json> [n_gpus]
#
#  Ej:
#    bash tools/eval_parallel.sh salamandra_v3 \
#         nsumonte/higia-salamandra7b-medical-es-v3 \
#         data/questions_mcq_salamandra_v3_formatted.json 8
# ============================================================
set -u

# El script se resuelve desde su PROPIA ubicacion: la reorganizacion a ~/higia/
# movio tools/ y el `cd` de abajo dejaba de encontrar eval_accuracy.py (fallaron
# los 8 shards del Tier 2 el 2026-08-16). HIGIA_UQ_DIR sigue mandando donde se
# ESCRIBE (eval_out/), que es lo unico que deberia depender del entorno.
TOOLS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$TOOLS_DIR/eval_accuracy.py" ] || { echo "✗ no encuentro $TOOLS_DIR/eval_accuracy.py"; exit 1; }

NAME="${1:?falta nombre}"
REPO="${2:?falta repo}"
QJSON="${3:?falta questions_json}"
NGPU="${4:-8}"
MAX_NEW="${MAX_NEW:-1024}"

cd "${HIGIA_UQ_DIR:-$HOME/higia-uq}"
mkdir -p eval_out "eval_out/${NAME}_shards"

[ -f "$QJSON" ] || { echo "✗ no existe $QJSON"; exit 1; }

echo "==== $NAME · data-parallel en $NGPU GPUs · $(date) ===="

# lanzar 1 proceso por GPU, cada uno con su shard
pids=()
for g in $(seq 0 $((NGPU-1))); do
  OUT="eval_out/${NAME}_shards/shard_${g}.jsonl"
  LOG="eval_out/${NAME}_shards/shard_${g}.log"
  echo "  GPU $g -> shard $g/$NGPU  ($LOG)"
  CUDA_VISIBLE_DEVICES=$g python "$TOOLS_DIR/eval_accuracy.py" \
      --repo "$REPO" \
      --questions "$QJSON" \
      --shard "${g}/${NGPU}" \
      --max_new "$MAX_NEW" \
      --out "$OUT" > "$LOG" 2>&1 &
  pids+=($!)
done

echo "  esperando a los $NGPU procesos..."
fail=0
for pid in "${pids[@]}"; do
  wait "$pid" || fail=$((fail+1))
done
[ $fail -gt 0 ] && echo "  ⚠ $fail shard(s) fallaron — revisa los .log en eval_out/${NAME}_shards/"

# juntar shards en un único jsonl
MERGED="eval_out/${NAME}.jsonl"
cat eval_out/${NAME}_shards/shard_*.jsonl > "$MERGED"

# accuracy total sobre el archivo juntado
python - "$MERGED" "$NAME" << 'PY'
import json, sys
path, name = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
n = len(rows)
acc_e = sum(r["pred_elicit"] == r["correct"] for r in rows) / n
have_text = [r for r in rows if r.get("pred_text") is not None]
acc_t = (sum(r["pred_text"] == r["correct"] for r in have_text) / len(have_text)) if have_text else 0.0
agree = (sum(r["pred_text"] == r["pred_elicit"] for r in have_text) / len(have_text)) if have_text else 0.0
notfin = sum(1 for r in rows if r.get("finished") is False)
print(f"\n=== {name} · TOTAL ===")
print(f"  preguntas         : {n}")
print(f"  accuracy (elicit) : {acc_e:.4f}")
print(f"  accuracy (texto)  : {acc_t:.4f}   (sobre {len(have_text)} con texto)")
print(f"  acuerdo elic/text : {agree:.4f}   (elic_vs_text)")
print(f"  sin terminar (eos): {notfin}/{n}")
print(f"  -> {path}")
PY

echo "==== $NAME terminado · $(date) ===="