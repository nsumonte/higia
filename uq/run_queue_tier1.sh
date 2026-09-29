#!/usr/bin/env bash
# ================================================================
# run_queue_tier1.sh — UQ + interpretabilidad para los 5 modelos del Tier 1.
#
#   qwen_v1_canon     Qwen3.5-9B x corpus v1 x trainer CANONICO  -> desconfunde
#                     corpus de trainer: las celdas v1/v2 previas son de abril,
#                     con el trainer legacy (LR 2e-5 constante, sin prompt_style).
#   llama_v4_1ep      Llama-3.1-8B x v4, SFT completo   } replican el hallazgo
#   llama_v4_top25    Llama-3.1-8B x v4, top 25% capas  } en 2a arquitectura
#   qwen_v4_top10     Qwen3.5-9B, top 10% de capas  } curva de fraccion,
#   qwen_v4_top50     Qwen3.5-9B, top 50% de capas  } junto al top25 ya medido
#
# SEEDS=3 por defecto (no 10): asi quedan a K IGUAL que los dos BASE. La entropia
# semantica y acc_majvote dependen de K, de modo que mezclarlos no es comparable.
# Los 12 modelos medidos con K=10 se recalculan con
#   python compute_uq.py --model_dir <dir> --max_seeds 3
# que es solo CPU y reusa los pkl ya generados.
#
# Los prompts y variantes NO son los mismos para todos: los Qwen usan el formato
# ChatML (qwen_v3) y los Llama el suyo (<|start_header_id|>, bloque cerrado en
# 'Respuesta:'). Cruzarlos invalida la medicion.
#
# Cada modelo lleva su propio corte (5º campo de MODELS), porque el problema del
# EOS es específico de Salamandra:
#   - Qwen: '<|im_end|>' es token único -> el eos normal dispara, sin corte.
#   - Salamandra: '<|im_end|>' son 7 subwords -> hay que cortar por cadena.
# Detalle: el BASE de Salamandra nunca vio la plantilla ChatML en entrenamiento,
# así que puede no emitir '<|im_end|>' nunca y agotar max_new_tokens igual. Se
# deja el corte activo por simetría con salamandra_v1; si no dispara, no estorba.
#
# EL EOS (heredado de run_queue_salamandra.sh):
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
#   nohup bash run_queue_tier1.sh > /data/higia_uq_tier1/queue.log 2>&1 &
#
# Perillas:
#   SEEDS=3 (default, para quedar a K igual que los BASE) · N_GPUS=8 · MAX_NEW=1024
#   N_QUESTIONS=8 SEEDS=1   -> smoke
#   ONLY=llama_v4_top25     -> un solo modelo
#   El corte va por modelo (5º campo de MODELS), no por env var.
#   SKIP_PROBE=1   -> solo generación + UQ
#   PROBE_ONLY=1   -> solo la fase E (reusa los pkl ya generados)
# ================================================================
set -uo pipefail

UQ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROMPTS=/home/nvidia/higia/shared/data/prompts
BASE="${BASE:-/data/higia_uq_tier1}"
# Cada BASE reusa las variantes de su contraparte entrenada: mismas preguntas,
# mismo formato de prompt, misma baraja por semilla. No se regeneran.
VAR_QWEN=/data/higia_uq_v4/variants/qwen_v3/qwen
VAR_LLAMA=/home/nvidia/higia/shared/data/prompts/variants/llama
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
SEEDS="${SEEDS:-3}"
TEMP="${TEMP:-0.6}"
TOPP="${TOPP:-0.9}"
MAX_NEW="${MAX_NEW:-1024}"
N_QUESTIONS="${N_QUESTIONS:-}"
ONLY="${ONLY:-}"
SKIP_PROBE="${SKIP_PROBE:-0}"
PROBE_ONLY="${PROBE_ONLY:-0}"

# OJO: se IGNORA un HF_HOME heredado a propósito. ~/.bashrc lo pisa con
# $HOME/.cache/huggingface (línea 126), que está vacío y en / (193 G, se llena).
# Eso abortó la corrida del 2026-08-10 07:11 en el pre-flight: los pesos están
# en /data/hf_cache. Para relocalizar de verdad, usa HF_HOME_FORCE.
export HF_HOME="${HF_HOME_FORCE:-/data/hf_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

# mid | repo del Hub | archivo de prompts | dir de variantes | stop_strings
MODELS=(
  "qwen_v1_canon|/data/higia_train/ckpts/higia_qwen3.5_9b_v1_canon_1ep/checkpoint-0-5515/tfmr|$PROMPTS/questions_mcq_qwen_v3_formatted.json|$VAR_QWEN|"
  "llama_v4_1ep|/data/higia_train/ckpts/higia_llama3.1_8b_v4_1ep/checkpoint-0-3732/tfmr|$PROMPTS/questions_mcq_llama_formatted.json|$VAR_LLAMA|"
  "llama_v4_top25|/data/higia_train/ckpts/higia_llama3.1_8b_v4_top25_1ep/checkpoint-0-3732/tfmr|$PROMPTS/questions_mcq_llama_formatted.json|$VAR_LLAMA|"
  "qwen_v4_top10|/data/higia_train/ckpts/higia_qwen3.5_9b_v4_top10_1ep/checkpoint-0-3732/tfmr|$PROMPTS/questions_mcq_qwen_v3_formatted.json|$VAR_QWEN|"
  "qwen_v4_top50|/data/higia_train/ckpts/higia_qwen3.5_9b_v4_top50_1ep/checkpoint-0-3732/tfmr|$PROMPTS/questions_mcq_qwen_v3_formatted.json|$VAR_QWEN|"
)

mkdir -p "$OUT" "$LOGS" "$UQOUT" "$PROBEOUT"

# ---- pre-flight ------------------------------------------------
fail() { echo "ERROR: $*" >&2; exit 1; }
for f in "$GEN" "$ELICIT" "$COMPUTE" "$PROBE" "$TARGETS"; do
  [ -f "$f" ] || fail "falta $f"
done
for spec in "${MODELS[@]}"; do
  IFS='|' read -r mid mpath qfile vdir stop <<< "$spec"
  [ -n "$ONLY" ] && [ "$ONLY" != "$mid" ] && continue
  # mpath puede ser un dir local o un repo del Hub (org/nombre) ya cacheado
  if [ -d "$mpath" ]; then
    [ -f "$mpath/config.json" ] || fail "[$mid] sin config.json en $mpath"
  else
    case "$mpath" in
      */*) ;;
      *) fail "[$mid] '$mpath' no es dir local ni repo del Hub (falta 'org/nombre')" ;;
    esac
    # la caché de HF codifica 'org/nombre' como 'models--org--nombre' (doble guion)
    snap="${HF_HOME}/hub/models--${mpath//\//--}"
    [ -d "$snap" ] || fail "[$mid] $mpath no está en la caché ($snap); bájalo antes o exporta HF_TOKEN"
  fi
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
  local mid=$1 mpath=$2 qfile=$3 tag=$4 t=$5 tp=$6 seed=$7 extra=$8 stop=${9:-}
  local N chunk g start end pids=() have expected
  # '<|im_end|>' va como array para que las metachars no lleguen al parser del shell
  local stop_arg=(); [ -n "$stop" ] && stop_arg=(--stop_strings "$stop")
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
  local mid=$1 mpath=$2 qfile=$3 vdir=$4 stop=${5:-}
  echo "================================================================"
  echo "==== [$mid]  $(date '+%F %T')"
  echo "     modelo : $mpath"
  echo "     prompts: $(basename "$qfile")"
  echo "     corte  : ${stop:-(ninguno: el eos del tokenizer basta)}"
  echo "================================================================"

  if [ "$PROBE_ONLY" -eq 0 ]; then
    echo "  A) greedy canónico (8 GPUs) ..."
    gen_pass "$mid" "$mpath" "$qfile" "greedy" 0.0 1.0 0 "" "$stop" || { echo "  ✗ [$mid] greedy falló, salto el modelo"; return 1; }
    echo "  B) $SEEDS semillas (baraja por semilla, --light) ..."
    for s in $(seq 0 $((SEEDS-1))); do
      local tag; tag=$(printf "seed%02d" "$s")
      gen_pass "$mid" "$mpath" "$vdir/questions_${tag}.json" "$tag" "$TEMP" "$TOPP" "$s" "--light --skip_langid" "$stop"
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
echo "# run_queue_bases.sh  ·  inicio $(date '+%F %T')"
echo "#   GPUs=$N_GPUS · SEEDS=$SEEDS · temp=$TEMP · max_new=$MAX_NEW"
echo "#   preguntas=${N_QUESTIONS:-TODAS} · solo=${ONLY:-los 5 del Tier 1} · probe=$([ "$SKIP_PROBE" -eq 1 ] && echo NO || echo si)"
echo "#   salida=$BASE  (sin upload, sin purge — no borra nada)"
echo "################################################################"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed 's/^/#  gpu /'
df -h /data | tail -1 | sed 's/^/#  /'
echo

for spec in "${MODELS[@]}"; do
  IFS='|' read -r mid mpath qfile vdir stop <<< "$spec"
  [ -n "$ONLY" ] && [ "$ONLY" != "$mid" ] && continue
  process_model "$mid" "$mpath" "$qfile" "$vdir" "$stop"
done

echo "################################################################"
echo "# COLA TERMINADA $(date '+%F %T')"
echo "#   UQ    : $UQOUT/"
echo "#   probes: $PROBEOUT/"
echo "#   pkls  : $OUT/"
echo "# Para enlazar los resultados en las carpetas de modelo:"
echo "#   bash $UQ_DIR/link_tier1_results.sh"
echo "################################################################"
