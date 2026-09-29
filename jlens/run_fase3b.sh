#!/usr/bin/env bash
# Segunda pasada del analisis: rehace lo que la primera corrio prematuramente y
# añade el control de longitud de la lente de MCQ.
#
# La primera pasada esperaba a que no hubiera procesos `fit_lens.py`, y pillo un
# hueco ENTRE trabajos de la cola: leyo `en_med` antes de que existiera y se
# salto el jackknife de top10/top50. Aqui se espera al proceso de la **cola**,
# que es el que de verdad delimita el trabajo.
set -uo pipefail

cd /home/nvidia/higia
export HF_HOME="${HF_HOME:-/data/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
J=shared/jlens
LENTES=/data/jlens/lenses/qwen35-9b_BASE

paso() { echo; echo "############ $(date +%F\ %T) · $* ############"; }

paso "esperando a que termine la COLA (no solo los fiteos sueltos)"
while pgrep -f "run_queue_lenses[.]sh" >/dev/null; do sleep 60; done
while pgrep -f "shared/jlens/(fit|merge)_lens.py" >/dev/null; do sleep 30; done
echo "cola terminada, GPUs libres"

paso "1/6 · lectura de en_med (la primera pasada la leyo antes de existir)"
OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0 \
  python $J/merge_lens.py --in_dir /data/jlens/qwen35-9b_BASE/en_med \
    --out $LENTES/lens_en_med.pt --report_layers 8,12,16,20,24,28,30 --validate 2>&1 \
  | grep -E "^\[disc\]"

paso "2/6 · matrices del 2x2"
for PAR in "es_wiki:en_wiki:idioma_general" "es_med:en_med:idioma_medico" \
           "es_med:es_wiki:dominio_es" "en_med:en_wiki:dominio_en"; do
  IFS=: read -r A B N <<< "$PAR"
  echo "--- $N ($A vs $B)"
  OMP_NUM_THREADS=16 python $J/compare_lenses.py --a $LENTES/lens_$A.pt --b $LENTES/lens_$B.pt \
    --etiqueta_a "$A" --etiqueta_b "$B" --out /data/jlens/cmp_2x2_$N.json 2>&1 | tail -3
done

paso "3/6 · jackknife pareado de top10 y top50 contra el SFT completo"
for ARM in top10 top50; do
  D=/data/jlens/qwen35-9b_v4_${ARM}_1ep/es_med
  [[ -d "$D" ]] || { echo "SIGUE FALTANDO $D"; continue; }
  OMP_NUM_THREADS=32 python $J/compare_ci.py \
    --base /data/jlens/qwen35-9b_BASE/es_med_n100_backup \
    --b /data/jlens/qwen35-9b_v4_1ep/es_med \
    --c "$D" --etiqueta_b full --etiqueta_c "$ARM" \
    --patron "lens_shard[0-9].pt" \
    --out /data/jlens/compare_ci_${ARM}.json 2>&1 | grep -vE "replica" | tail -18
done
cp -f /data/jlens/compare_ci.json /data/jlens/compare_ci_top25.json 2>/dev/null

paso "4/6 · ¿el cruce sigue al limite de congelamiento?"
python $J/cruce_vs_limite.py 2>&1 | tail -12

paso "5/6 · control de longitud: lente chatml fiteada a 256 tokens"
# El MCQ se lee en la ULTIMA posicion, y los prompts tienen mediana 168 tokens,
# asi que la lente de 128 se aplicaba fuera de su distribucion de fiteo. Esta
# controla ese confound.
CORPUS=/data/jlens/corpus/fit_chatml_mcq_100.json TAG=chatml_mcq_256 \
  MAX_SEQ_LEN=256 MODEL_PATH=Qwen/Qwen3.5-9B MODEL_SLUG=qwen35-9b_BASE \
  bash $J/run_fit_lens.sh > shared/jlens/logs/jlens_chatml256.log 2>&1 \
  && echo "lente de 256 lista" || echo "FALLO el fiteo de 256"

paso "6/6 · MCQ con las dos lentes (128 y 256) y su analisis"
for TAG in chatml_mcq chatml_mcq_256; do
  LP=$LENTES/lens_$TAG.pt
  [[ -f "$LP" ]] || { echo "falta $LP, salto"; continue; }
  echo "=== MCQ con $TAG ==="
  OUT=/data/jlens/mcq_$TAG
  mkdir -p "$OUT" && rm -f "$OUT"/mcq_shard*.jsonl
  PIDS=()
  for g in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$g python $J/mcq_silencioso.py --lens "$LP" --shard "$g/8" \
      --out_dir "$OUT" > "$OUT/shard$g.log" 2>&1 &
    PIDS+=($!)
  done
  for i in "${!PIDS[@]}"; do wait "${PIDS[$i]}" || echo "shard $i FALLO"; done
  OMP_NUM_THREADS=8 python $J/mcq_analiza.py --in_dir "$OUT" 2>&1 | grep -E "^\[mcq\]"
done

paso "TERMINADO"
