#!/usr/bin/env bash
# eval_incorpus: base vs v7 sobre las 5394 preguntas de PubMed held-out.
# Dos versiones: barajada (la defendible, clave plana) y sin barajar (clave
# A=59%); la diferencia mide el sesgo posicional en este set.
set -u
cd /home/nvidia/eunacom_variantes
PY=/home/nvidia/eunacom_eval/.venv/bin/python
export PATH=/home/nvidia/eunacom_eval/.venv/bin:$PATH
export HF_HOME=/data/hf_cache HF_TOKEN="${HF_TOKEN:-${TOKEN_POR_ENTORNO}}"
OUT=eval_out/vllm; mkdir -p "$OUT"

corre() {  # corre <nombre> <repo>
  local NOM="$1" REPO="$2"
  echo; echo "############ $NOM ############"
  local QS="prompts/incorpus_original_formatted.json prompts/incorpusNS_original_formatted.json"
  local pids=()
  for g in $(seq 0 7); do
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_vllm.py --repo "$REPO" \
      --questions $QS \
      --out "$OUT/${NOM}__incorpus.s${g}.jsonl" "$OUT/${NOM}__incorpusNS.s${g}.jsonl" \
      --shard "${g}/8" --max_new 4096 --response_format native \
      > "$OUT/${NOM}_ic_shard${g}.log" 2>&1 &
    pids+=($!)
  done
  local malos=0; for p in "${pids[@]}"; do wait "$p" || malos=$((malos+1)); done
  [ "$malos" -eq 0 ] || echo "  ⚠ $malos de 8 shards fallaron"
  for v in incorpus incorpusNS; do
    cat "$OUT/${NOM}__${v}".s*.jsonl > "$OUT/${NOM}__${v}.jsonl" 2>/dev/null
    "$PY" -c "
import json;R=[json.loads(l) for l in open('$OUT/${NOM}__${v}.jsonl') if l.strip()]
print('  %-12s n=%5d acc=%.4f finished=%.3f'%('$v',len(R),sum(r['ok'] for r in R)/len(R),sum(r['finished'] for r in R)/len(R)))"
  done
}

corre ic_base   Qwen/Qwen3.5-9B
corre ic_v7     /data/higia_train/vllm/v7_top25_ep2
echo; echo "==== eval_incorpus terminada · $(date) ===="
