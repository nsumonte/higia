#!/usr/bin/env bash
# ============================================================
#  cola_abierta_rescate2.sh — segunda pasada del rescate: openbio8.
#
#  La primera pasada le paso `nubes` a eval_ner_clinico.py, que no conoce ese
#  conjunto (NUBes se evalua con eval_nubes.py, es otra tarea: negacion e
#  incertidumbre). Aqui se separan las dos llamadas:
#    · eval_ner_clinico.py  -> distemist,symptemist,drugtemist   (7 shards)
#    · eval_nubes.py        -> nubes                             (8 shards)
#  Ambas con la plantilla prestada de Llama-3 (no 3.1: esa inyecta un bloque
#  system con fecha que el modelo no vio y colapsa su salida a JSON vacio).
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
source tools/entorno.sh
PY="$VENV/bin/python"
PL="NousResearch/Meta-Llama-3-8B-Instruct"
REPO="aaditya/Llama3-OpenBioLLM-8B"
n=openbio8

# esperar a que termine la primera pasada (med42_8)
while ! grep -q FIN_RESCATE_ABIERTA logs/rescate_abierta.log 2>/dev/null; do sleep 30; done
for _ in $(seq 1 90); do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)
  [ "$u" -eq 0 ] && break || sleep 10
done

echo "==== $n NER · $(date +%H:%M:%S) ===="
pids=()
for g in $(seq 0 6); do
  CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_ner_clinico.py \
    --repo "$REPO" --plantilla_de "$PL" \
    --dataset distemist,symptemist,drugtemist --shard "${g}/7" \
    --salida "eval_out/abierta/${n}.s${g}.jsonl" \
    > "eval_out/abierta/${n}_rescate_s${g}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || true; done
for d in distemist symptemist drugtemist; do
  cat eval_out/abierta/${n}.s*_${d}.jsonl > "eval_out/abierta/${n}_${d}.jsonl" 2>/dev/null
  echo "  $n/$d: $(wc -l < eval_out/abierta/${n}_${d}.jsonl) docs"
done

for _ in $(seq 1 90); do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)
  [ "$u" -eq 0 ] && break || sleep 10
done

echo "==== $n NUBes · $(date +%H:%M:%S) ===="
pids=()
for g in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_nubes.py \
    --repo "$REPO" --plantilla_de "$PL" --shard "${g}/8" \
    --salida "eval_out/abierta/${n}_nubes.s${g}.jsonl" \
    > "eval_out/abierta/${n}_nubes_rescate_s${g}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || true; done
cat eval_out/abierta/${n}_nubes.s*.jsonl > "eval_out/abierta/${n}_nubes.jsonl" 2>/dev/null
echo "  $n/nubes: $(wc -l < eval_out/abierta/${n}_nubes.jsonl) frases"
echo "FIN_RESCATE2 $(date)"
