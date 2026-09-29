#!/bin/bash
# ================================================================
# run_all.sh — generación + elicitación, 1 modelo a la vez, 8 GPUs.
#
# Por modelo:
#  A) 1 pasada GREEDY (orden canónico)  -> logit lens + probing + single-pass UQ
#  B) K semillas, cada una con SU baraja de opciones (data/variants/<fam>/questions_seedNN.json)
#     -> Semantic Entropy + accuracy sin sesgo de posición.  Cada pasada se trocea en 8 GPUs.
#  C) ELICITACIÓN forward-only (reusa gen_ids): la letra la decide el modelo, no un regex.
#     1 carga de modelo por GPU, procesa su shard de las 11 carpetas.
#  D) sube results_gen/<MODELO> a HF y borra local + caché.
#
# Requisitos: setup.sh (parche aplicado), HF_TOKEN exportado.
# Uso:  bash run_all.sh   |   N_QUESTIONS=8 SEEDS=2 ONLY=qwen_v1 bash run_all.sh
#       nohup bash run_all.sh > run.log 2>&1 &
# ================================================================
set -uo pipefail

GEN="scripts/logit_lens_v2.py"
ELICIT="scripts/extract_predictions.py"
MKVAR="scripts/make_shuffled_variants.py"
QFILE_LLAMA="./data/questions_mcq_llama_formatted.json"
QFILE_QWEN="./data/questions_mcq_qwen_formatted.json"
TARGETS="./data/targets_trilingual.json"
VARIANTS="./data/variants"

OUT="./results_gen"; LOGS="./logs_gen"; N_GPUS="${N_GPUS:-8}"
SEEDS="${SEEDS:-10}"; TEMP="${TEMP:-0.6}"; TOPP="${TOPP:-0.9}"; MAX_NEW="${MAX_NEW:-1024}"
N_QUESTIONS="${N_QUESTIONS:-}"; ONLY="${ONLY:-}"
HF_DATASET_REPO="${HF_DATASET_REPO:-tu_usuario/higia-uq-pkls}"
DO_UPLOAD="${DO_UPLOAD:-1}"; DO_PURGE="${DO_PURGE:-1}"

MODELS=(
  "llama_v1|nsumonte/higia-llama3.1-8b-medical-es|llama"
  "llama_v2|nsumonte/higia-llama3.1-8b-medical-es-v2|llama"
  "qwen_v1|nsumonte/higia-qwen3.5-9b-medical-es|qwen"
  "qwen_v2|nsumonte/higia-qwen3.5-9b-medical-es-dataset-v2|qwen"
  "llama_base|meta-llama/Llama-3.1-8B-Instruct|llama"
  "qwen_base|Qwen/Qwen3.5-9B|qwen"
)

for f in "$GEN" "$ELICIT" "$MKVAR" "$QFILE_LLAMA" "$QFILE_QWEN" "$TARGETS"; do
  [ -f "$f" ] || { echo "ERROR: falta $f"; exit 1; }
done
[ -n "${HF_TOKEN:-}" ] || echo "AVISO: HF_TOKEN no exportado."
mkdir -p "$OUT" "$LOGS"
export HF_HUB_ENABLE_HF_TRANSFER=1
count() { python -c "import json,sys;print(len(json.load(open(sys.argv[1]))))" "$1"; }

# 0) Variantes barajadas (una vez; dependen solo del dataset)
if [ ! -d "$VARIANTS/llama" ] || [ ! -d "$VARIANTS/qwen" ]; then
  echo ">>> Generando variantes barajadas (K=$SEEDS)"
  python "$MKVAR" --questions_file "$QFILE_LLAMA" --family llama --n_seeds "$SEEDS" --out_dir "$VARIANTS"
  python "$MKVAR" --questions_file "$QFILE_QWEN"  --family qwen  --n_seeds "$SEEDS" --out_dir "$VARIANTS"
fi

# Una pasada de generación troceada en N_GPUS shards.
gen_pass() {
  local mid=$1 repo=$2 qfile=$3 tag=$4 t=$5 tp=$6 seed=$7 extra=$8
  local N chunk g start end pids=()
  N=$(count "$qfile"); [ -n "$N_QUESTIONS" ] && N=$(( N_QUESTIONS < N ? N_QUESTIONS : N ))
  chunk=$(( (N + N_GPUS - 1) / N_GPUS ))
  for g in $(seq 0 $((N_GPUS-1))); do
    start=$(( g*chunk )); end=$(( start+chunk ))
    [ "$start" -ge "$N" ] && continue; [ "$end" -gt "$N" ] && end=$N
    CUDA_VISIBLE_DEVICES=$g HF_TOKEN="${HF_TOKEN:-}" python "$GEN" \
      --hf_repo "$repo" --model_id "$tag" --questions_file "$qfile" --targets_file "$TARGETS" \
      --output_dir "$OUT/$mid" --max_subwords 1 --max_new_tokens "$MAX_NEW" \
      --temperature "$t" --top_p "$tp" --seed "$seed" \
      --shard_id "$g" --start_idx "$start" --end_idx "$end" $extra \
      >> "$LOGS/${mid}_${tag}_gpu${g}.log" 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}"
}

# Fase de elicitación: 1 carga por GPU, su shard de TODAS las carpetas (greedy+semillas).
elicit_phase() {
  local mid=$1 repo=$2 fam=$3 qcanon=$4
  local pids=()
  for g in $(seq 0 $((N_GPUS-1))); do
    # construye el jobs_file de esta GPU
    python - "$OUT/$mid" "$g" "$N_GPUS" "$SEEDS" "$qcanon" "$VARIANTS/$fam" \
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
    CUDA_VISIBLE_DEVICES=$g HF_TOKEN="${HF_TOKEN:-}" python "$ELICIT" \
      --hf_repo "$repo" --jobs_file "$LOGS/${mid}_elicit_jobs_g${g}.json" --shard_id "$g" \
      >> "$LOGS/${mid}_elicit_gpu${g}.log" 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}"
  # predictions_greedy.json (qid->letra canónica) para el probe
  python - "$OUT/$mid" <<'PY'
import json, glob, os, sys
base = sys.argv[1]; preds = {}
for p in glob.glob(os.path.join(base, "greedy", "elicited_shard*.jsonl")):
    for line in open(p, encoding="utf-8"):
        r = json.loads(line); preds[r["qid"]] = r["elicited_canonical"]
json.dump(preds, open(os.path.join(base, "predictions_greedy.json"), "w"))
print(f"  predictions_greedy.json: {len(preds)} preds")
PY
}

process_model() {
  local mid=$1 repo=$2 fam=$3
  local qfile; [ "$fam" = "qwen" ] && qfile="$QFILE_QWEN" || qfile="$QFILE_LLAMA"
  echo "==== [$mid] $repo  ($(date '+%F %T')) ===="
  echo "  A) greedy ..."
  gen_pass "$mid" "$repo" "$qfile" "greedy" 0.0 1.0 0 ""
  echo "  B) semillas (baraja por semilla) ..."
  for s in $(seq 0 $((SEEDS-1))); do
    local tag; tag=$(printf "seed%02d" "$s")
    gen_pass "$mid" "$repo" "$VARIANTS/$fam/questions_seed${tag#seed}.json" "$tag" "$TEMP" "$TOPP" "$s" "--light --skip_langid"
  done
  echo "  C) elicitación (forward-only) ..."
  elicit_phase "$mid" "$repo" "$fam" "$qfile"
  echo "  generación+elicitación: $(date '+%F %T')"

  if [ "$DO_UPLOAD" -eq 1 ]; then
    echo "  D) subiendo -> $HF_DATASET_REPO:$mid"
    if huggingface-cli upload "$HF_DATASET_REPO" "$OUT/$mid" "$mid" --repo-type dataset \
         >> "$LOGS/${mid}_upload.log" 2>&1; then
      echo "  upload OK"
      if [ "$DO_PURGE" -eq 1 ]; then
        rm -rf "$OUT/$mid"
        rm -rf "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--${repo//\//--}"
        echo "  borrado local + caché de $repo"
      fi
    else
      echo "  ERROR upload (ver $LOGS/${mid}_upload.log); NO borro."
    fi
  fi
  echo "==== [$mid] listo ===="; echo
}

echo "############ run_all.sh  GPUs=$N_GPUS K=$SEEDS temp=$TEMP max_new=$MAX_NEW"
echo "repo=$HF_DATASET_REPO upload=$DO_UPLOAD purge=$DO_PURGE preguntas=${N_QUESTIONS:-TODAS}"
for spec in "${MODELS[@]}"; do
  IFS='|' read -r mid repo fam <<< "$spec"
  [ -n "$ONLY" ] && [ "$ONLY" != "$mid" ] && continue
  process_model "$mid" "$repo" "$fam"
done
echo "LISTO. Probing: run_probe.sh (--pkl_dir $OUT/<M>/greedy, --predictions_file $OUT/<M>/predictions_greedy.json)"
echo "       UQ: python compute_uq.py --model_dir $OUT/<M> --out uq_out/<M>.csv"
