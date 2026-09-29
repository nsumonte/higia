#!/usr/bin/env bash
# 5 semillas de barajado, base y v7, sobre las 1229 de EUNACOM (el test set real).
#
# La evaluacion es GREEDY: repetirla con otra semilla de muestreo daria un
# resultado identico. La variabilidad que se mide aqui es la sensibilidad a
# DONDE cae cada alternativa, que es la convencion del proyecto
# (run_all.sh: "K seeded passes, each with its own option shuffle").
#
# Ademas una pasada del base con max_new=8192 sobre la semilla 1: el base
# trunca el 35% a 4096 y hay que descartar que eso lo este penalizando.
set -u
cd /home/nvidia/eunacom_variantes
PY=/home/nvidia/eunacom_eval/.venv/bin/python
export PATH=/home/nvidia/eunacom_eval/.venv/bin:$PATH
export HF_HOME=/data/hf_cache HF_TOKEN="${HF_TOKEN:-${TOKEN_POR_ENTORNO}}"
OUT=eval_out/vllm; mkdir -p "$OUT"
QS=""; for s in 1 2 3 4 5; do QS="$QS prompts/euS${s}_original_formatted.json"; done

corre() {
  local NOM="$1" REPO="$2" MN="${3:-4096}" SUF="${4:-}"
  local QQ="${5:-$QS}"
  echo; echo "############ $NOM${SUF} (max_new=$MN) ############"
  local OS=""; for f in $QQ; do
    s=$(basename "$f" | sed 's/_original_formatted.json//')
    OS="$OS $OUT/${NOM}${SUF}__${s}.SHARD.jsonl"; done
  local pids=()
  for g in $(seq 0 7); do
    OSG="${OS//.SHARD./.s${g}.}"
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_vllm.py --repo "$REPO" \
      --questions $QQ --out $OSG --shard "${g}/8" --max_new "$MN" \
      --response_format native > "$OUT/${NOM}${SUF}_semEU_shard${g}.log" 2>&1 &
    pids+=($!)
  done
  local malos=0; for p in "${pids[@]}"; do wait "$p" || malos=$((malos+1)); done
  [ "$malos" -eq 0 ] || echo "  ⚠ $malos de 8 shards fallaron"
  for f in $QQ; do
    s=$(basename "$f" | sed 's/_original_formatted.json//')
    cat "$OUT/${NOM}${SUF}__${s}".s*.jsonl > "$OUT/${NOM}${SUF}__${s}.jsonl" 2>/dev/null
    "$PY" -c "
import json;R=[json.loads(l) for l in open('$OUT/${NOM}${SUF}__${s}.jsonl') if l.strip()]
print('  %-10s n=%5d acc=%.4f finished=%.3f'%('$s',len(R),sum(r['ok'] for r in R)/len(R),sum(r['finished'] for r in R)/len(R)))"
  done
}

corre eu_base Qwen/Qwen3.5-9B
corre eu_v7   /data/higia_train/vllm/v7_top25_ep2
# control de truncacion: el base con el doble de presupuesto, semilla 1
corre eu_base Qwen/Qwen3.5-9B 8192 _mn8192 "prompts/euS1_original_formatted.json"
echo; echo "==== semillas terminadas · $(date) ===="
