#!/usr/bin/env bash
# ================================================================
# run_queue_salamandra.sh — UQ + interpretabilidad para salamandra-7b_v1.
#
# Clon de run_queue_v4.sh para el único modelo que quedó sin artefactos UQ.
# OJO: Salamandra se entrenó sobre corpus v1 (176.483), NO v4 — no es comparable
# con los 5 de run_queue_v4.sh, sino con qwen35-9b_v1_corpus-chico y
# llama31-8b_v1_corpus-chico, que sí tienen UQ.
#
# EL EOS (por qué este script existe aparte):
#   En el tokenizer de Salamandra '<|im_end|>' está en el vocabulario (id 5) pero
#   NO se reconoce al codificar texto: tok.encode('<|im_end|>') da 7 subwords
#   ['<','|','im','_','end','|','>']. El SFT lo entrenó así, de modo que el modelo
#   emite la CADENA literal, nunca el token 5 — y eos_token_id=[2,5] jamás dispara.
#   Resultado: tras cerrar la respuesta degenera en '>|>|>|...' hasta max_new_tokens
#   (144/1229 sin terminar en la eval de julio).
#   Se corta con --stop_strings '<|im_end|>' (STOP_STRINGS abajo), que además
#   ahorra ~la mitad de los tokens. Los Qwen NO lo necesitan.
#
# Cola SECUENCIAL: un modelo a la vez, usando las 8 GPUs en las fases
# de generación y elicitación. Por modelo:
#   A) 1 pasada GREEDY canónica (8 shards)      -> logit lens + probing + UQ single-pass
#   B) K semillas con baraja propia (8 shards)   -> Semantic Entropy
#   C) elicitación forward-only (1 carga/GPU)    -> la letra la decide el modelo
#   D) compute_uq.py                             -> CSV de UQ (AUROC/ECE/Brier, SE, G-NLL)
#   E) probe_layerwise.py                        -> interpretabilidad (1 GPU: no soporta sharding)
#
# Diferencias contra run_all.sh (por eso es un script aparte, no lo modifica):
#   - lee CHECKPOINTS LOCALES en /data, no repos del Hub (evita bajar ~95 GB)
#   - SIN upload y SIN purge: no borra nada
#   - prompts y variantes por modelo (los densos v4 y el MoE usan formatos distintos)
#   - escribe todo a /data (en / no cabe y se llena)
#   - reanudable: salta pasadas cuyos .pkl.gz ya están completos
#
# Uso:
#   cd ~/higia/shared/uq && source ~/higia-uq/.venv/bin/activate
#   nohup bash run_queue_salamandra.sh > /data/higia_uq_salamandra/queue.log 2>&1 &
#
# Perillas:
#   SEEDS=10 (default, igual que los 6 modelos ya medidos) · N_GPUS=8 · MAX_NEW=1024
#   N_QUESTIONS=8 SEEDS=1   -> smoke
#   STOP_STRINGS='<|im_end|>'  (default; vacío lo desactiva)
#   SKIP_PROBE=1   -> solo generación + UQ
#   PROBE_ONLY=1   -> solo la fase E (reusa los pkl ya generados)
# ================================================================
set -uo pipefail

UQ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROMPTS=/home/nvidia/higia/shared/data/prompts
BASE="${BASE:-/data/higia_uq_salamandra}"
# Las variantes viven siempre en el BASE real, no en el de un smoke.
SHARED_BASE=/data/higia_uq_salamandra
OUT=$BASE/results_gen
LOGS=$BASE/logs
UQOUT=$BASE/uq_out
PROBEOUT=$BASE/probe_out
TARGETS=$PROMPTS/targets_trilingual.json

GEN="$UQ_DIR/logit_lens_v2.py"
ELICIT="$UQ_DIR/extract_predictions.py"
COMPUTE="$UQ_DIR/compute_uq.py"
PROBE="$UQ_DIR/probe_layerwise.py"

N_GPUS="${N_GPUS:-8}"
SEEDS="${SEEDS:-10}"
TEMP="${TEMP:-0.6}"
TOPP="${TOPP:-0.9}"
MAX_NEW="${MAX_NEW:-1024}"
N_QUESTIONS="${N_QUESTIONS:-}"
ONLY="${ONLY:-}"
# '<|im_end|>' es multi-token en Salamandra: sin esto la generación no corta.
STOP_STRINGS="${STOP_STRINGS:-<|im_end|>}"
SKIP_PROBE="${SKIP_PROBE:-0}"
PROBE_ONLY="${PROBE_ONLY:-0}"

export HF_HOME="${HF_HOME:-/data/hf_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

C=/data/higia_train/ckpts
# mid | ruta del modelo | archivo de prompts | dir de variantes
MODELS=(
  "salamandra_v1|$C/higia_salamandra7b_runA_fase1/checkpoint-2-16545/tfmr|$PROMPTS/questions_mcq_salamandra_v3_formatted.json|$SHARED_BASE/variants/salamandra_v3/qwen"
)

mkdir -p "$OUT" "$LOGS" "$UQOUT" "$PROBEOUT"

# ---- pre-flight ------------------------------------------------
fail() { echo "ERROR: $*" >&2; exit 1; }
for f in "$GEN" "$ELICIT" "$COMPUTE" "$PROBE" "$TARGETS"; do
  [ -f "$f" ] || fail "falta $f"
done
for spec in "${MODELS[@]}"; do
  IFS='|' read -r mid mpath qfile vdir <<< "$spec"
  [ -n "$ONLY" ] && [ "$ONLY" != "$mid" ] && continue
  [ -d "$mpath" ] || fail "[$mid] no existe el modelo: $mpath"
  [ -f "$mpath/config.json" ] || fail "[$mid] sin config.json en $mpath"
  [ -f "$qfile" ] || fail "[$mid] no existe el archivo de prompts: $qfile"
  for s in $(seq 0 $((SEEDS-1))); do
    v=$(printf "%s/questions_seed%02d.json" "$vdir" "$s")
    [ -f "$v" ] || fail "[$mid] falta la variante $v (corre make_shuffled_variants.py --family qwen --end_anchor '<|im_end|>')"
  done
done
AVAIL=$(df -BG --output=avail /data | tail -1 | tr -dc '0-9')
[ "${AVAIL:-0}" -ge 200 ] || fail "solo ${AVAIL}G libres en /data; se esperan ~40G de pkls"
NG=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
[ "$NG" -ge "$N_GPUS" ] || fail "pedí $N_GPUS GPUs y hay $NG"

count() { python -c "import json,sys;print(len(json.load(open(sys.argv[1]))))" "$1"; }

# ---- una pasada de generación, troceada en N_GPUS shards -------
gen_pass() {
  local mid=$1 mpath=$2 qfile=$3 tag=$4 t=$5 tp=$6 seed=$7 extra=$8
  local N chunk g start end pids=() have expected
  # '<|im_end|>' va como array para que las metachars no lleguen al parser del shell
  local stop_arg=(); [ -n "$STOP_STRINGS" ] && stop_arg=(--stop_strings "$STOP_STRINGS")
  N=$(count "$qfile"); [ -n "$N_QUESTIONS" ] && N=$(( N_QUESTIONS < N ? N_QUESTIONS : N ))
  expected=$N
  have=$(ls "$OUT/$mid/$tag"/*_gen.pkl.gz 2>/dev/null | wc -l)
  if [ "$have" -ge "$expected" ]; then
    echo "    [$tag] ya completo ($have/$expected pkls) — salto"; return 0
  fi
  [ "$have" -gt 0 ] && echo "    [$tag] parcial ($have/$expected) — regenero la pasada"
  chunk=$(( (N + N_GPUS - 1) / N_GPUS ))
  for g in $(seq 0 $((N_GPUS-1))); do
    start=$(( g*chunk )); end=$(( start+chunk ))
    [ "$start" -ge "$N" ] && continue
    [ "$end" -gt "$N" ] && end=$N
    # OJO: logit_lens_v2.py escribe en <output_dir>/<model_id>/, así que aquí
    # model_id ES EL TAG (greedy / seedNN) — igual que en run_all.sh. Pasar el
    # nombre del modelo crea <output_dir>/<mid>/<mid>/ y rompe todo lo de abajo.
    CUDA_VISIBLE_DEVICES=$g python "$GEN" \
      --hf_repo "$mpath" --model_id "$tag" --questions_file "$qfile" --targets_file "$TARGETS" \
      --output_dir "$OUT/$mid" --max_subwords 1 --max_new_tokens "$MAX_NEW" \
      --temperature "$t" --top_p "$tp" --seed "$seed" \
      --shard_id "$g" --start_idx "$start" --end_idx "$end" $extra \
      ${stop_arg[@]+"${stop_arg[@]}"} \
      >> "$LOGS/${mid}_${tag}_gpu${g}.log" 2>&1 &
    pids+=($!)
  done
  local bad=0
  for p in "${pids[@]}"; do wait "$p" || bad=$((bad+1)); done
  have=$(ls "$OUT/$mid/$tag"/*_gen.pkl.gz 2>/dev/null | wc -l)
  echo "    [$tag] $have/$expected pkls${bad:+ · $bad shard(s) con error}"
  [ "$have" -gt 0 ] || return 1
}

# ---- elicitación: 1 carga por GPU, su shard de TODAS las carpetas
elicit_phase() {
  local mid=$1 mpath=$2 qcanon=$3 vdir=$4
  local pids=()
  for g in $(seq 0 $((N_GPUS-1))); do
    python - "$OUT/$mid" "$g" "$N_GPUS" "$SEEDS" "$qcanon" "$vdir" \
        "$LOGS/${mid}_elicit_jobs_g${g}.json" <<'PY'
import json, glob, math, os, sys
base, g, ng, seeds, qcanon, vdir, outjobs = sys.argv[1:8]
g, ng, seeds = int(g), int(ng), int(seeds)
def shard(n):
    c = math.ceil(n/ng); s = g*c; e = min(s+c, n)
    return (s, e) if s < n else None
jobs = []
dirs = [("greedy", qcanon)] + [(f"seed{i:02d}", os.path.join(vdir, f"questions_seed{i:02d}.json"))
                               for i in range(seeds)]
for tag, qf in dirs:
    d = os.path.join(base, tag)
    npkl = len(glob.glob(os.path.join(d, "*_gen.pkl.gz")))
    sh = shard(npkl)
    if not sh or not os.path.exists(qf):
        continue
    jobs.append(dict(pkl_dir=d, questions_file=qf,
                     out_file=os.path.join(d, f"elicited_shard{g}.jsonl"),
                     start_idx=sh[0], end_idx=sh[1]))
json.dump(jobs, open(outjobs, "w"))
PY
    CUDA_VISIBLE_DEVICES=$g python "$ELICIT" \
      --hf_repo "$mpath" --jobs_file "$LOGS/${mid}_elicit_jobs_g${g}.json" --shard_id "$g" \
      >> "$LOGS/${mid}_elicit_gpu${g}.log" 2>&1 &
    pids+=($!)
  done
  local bad=0
  for p in "${pids[@]}"; do wait "$p" || bad=$((bad+1)); done
  [ "$bad" -eq 0 ] || echo "    ⚠ $bad proceso(s) de elicitación con error"
  python - "$OUT/$mid" <<'PY'
import json, glob, os, sys
base = sys.argv[1]; preds = {}
for p in glob.glob(os.path.join(base, "greedy", "elicited_shard*.jsonl")):
    for line in open(p, encoding="utf-8"):
        r = json.loads(line); preds[r["qid"]] = r["elicited_canonical"]
json.dump(preds, open(os.path.join(base, "predictions_greedy.json"), "w"))
print(f"    predictions_greedy.json: {len(preds)} preds")
PY
}

process_model() {
  local mid=$1 mpath=$2 qfile=$3 vdir=$4
  echo "================================================================"
  echo "==== [$mid]  $(date '+%F %T')"
  echo "     modelo : $mpath"
  echo "     prompts: $(basename "$qfile")"
  echo "================================================================"

  if [ "$PROBE_ONLY" -eq 0 ]; then
    echo "  A) greedy canónico (8 GPUs) ..."
    gen_pass "$mid" "$mpath" "$qfile" "greedy" 0.0 1.0 0 "" || { echo "  ✗ [$mid] greedy falló, salto el modelo"; return 1; }
    echo "  B) $SEEDS semillas (baraja por semilla, --light) ..."
    for s in $(seq 0 $((SEEDS-1))); do
      local tag; tag=$(printf "seed%02d" "$s")
      gen_pass "$mid" "$mpath" "$vdir/questions_${tag}.json" "$tag" "$TEMP" "$TOPP" "$s" "--light --skip_langid"
    done
    echo "  C) elicitación forward-only (8 GPUs) ..."
    elicit_phase "$mid" "$mpath" "$qfile" "$vdir"
    echo "  D) compute_uq ..."
    python "$COMPUTE" --model_dir "$OUT/$mid" --questions_file "$qfile" \
      --out "$UQOUT/${mid}.csv" > "$LOGS/${mid}_uq.log" 2>&1 \
      && { echo "    -> $UQOUT/${mid}.csv"; sed -n '1,2p' "$UQOUT/${mid}.csv" | sed 's/^/       /'; } \
      || echo "    ⚠ compute_uq falló, ver $LOGS/${mid}_uq.log"
  fi

  if [ "$SKIP_PROBE" -eq 0 ]; then
    echo "  E) probe_layerwise (1 GPU: el script no soporta sharding) ..."
    local pred="$OUT/$mid/predictions_greedy.json"
    local pred_arg=""; [ -f "$pred" ] && pred_arg="--predictions_file $pred"
    local lim=""; [ -n "$N_QUESTIONS" ] && lim="--limit $N_QUESTIONS"
    CUDA_VISIBLE_DEVICES=0 python "$PROBE" \
      --hf_repo "$mpath" --model_id "$mid" \
      --questions_file "$qfile" --targets_file "$TARGETS" \
      --pkl_dir "$OUT/$mid/greedy" --output_dir "$PROBEOUT" \
      --max_subwords 1 $pred_arg $lim \
      > "$LOGS/${mid}_probe.log" 2>&1 \
      && echo "    -> $PROBEOUT/$mid/ ($(ls "$PROBEOUT/$mid" 2>/dev/null | wc -l) archivos)" \
      || echo "    ⚠ probe falló, ver $LOGS/${mid}_probe.log"
  fi
  echo "==== [$mid] listo  $(date '+%F %T')"; echo
}

echo "################################################################"
echo "# run_queue_v4.sh  ·  inicio $(date '+%F %T')"
echo "#   GPUs=$N_GPUS · SEEDS=$SEEDS · temp=$TEMP · max_new=$MAX_NEW"
echo "#   preguntas=${N_QUESTIONS:-TODAS} · solo=${ONLY:-los 5} · probe=$([ "$SKIP_PROBE" -eq 1 ] && echo NO || echo si)"
echo "#   salida=$BASE  (sin upload, sin purge — no borra nada)"
echo "################################################################"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed 's/^/#  gpu /'
df -h /data | tail -1 | sed 's/^/#  /'
echo

for spec in "${MODELS[@]}"; do
  IFS='|' read -r mid mpath qfile vdir <<< "$spec"
  [ -n "$ONLY" ] && [ "$ONLY" != "$mid" ] && continue
  process_model "$mid" "$mpath" "$qfile" "$vdir"
done

echo "################################################################"
echo "# COLA TERMINADA $(date '+%F %T')"
echo "#   UQ    : $UQOUT/"
echo "#   probes: $PROBEOUT/"
echo "#   pkls  : $OUT/"
echo "# Para enlazar los resultados en las carpetas de modelo:"
echo "#   bash $UQ_DIR/link_salamandra_results.sh"
echo "################################################################"
