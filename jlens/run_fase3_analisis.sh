#!/usr/bin/env bash
# Encadena TODO el analisis que queda, en cuanto la cola de lentes libere las GPUs.
# Pensado para correr desatendido:
#
#   cd ~/higia && source ~/higia-uq/.venv/bin/activate
#   setsid nohup bash shared/jlens/run_fase3_analisis.sh > shared/jlens/logs/fase3_analisis.log 2>&1 &
set -uo pipefail

cd /home/nvidia/higia
export HF_HOME="${HF_HOME:-/data/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
J=shared/jlens
LENTES=/data/jlens/lenses/qwen35-9b_BASE

paso() { echo; echo "############ $(date +%F\ %T) · $* ############"; }

paso "esperando a que terminen los fiteos"
while pgrep -f "shared/jlens/(fit|merge)_lens.py" >/dev/null; do sleep 60; done
echo "GPUs libres"

# ---------------------------------------------------------------- sondas
paso "1/7 · filtro de conocimiento sobre las 102 sondas candidatas"
OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0 \
  python $J/check_sondas.py --check_modelo --fix 2>&1 | tail -25

# ------------------------------------------------------- 2x2 idioma/dominio
paso "2/7 · lectura de las 4 lentes del diseño 2x2 (idioma x dominio)"
for TAG in es_med es_wiki en_med en_wiki; do
  echo "--- $TAG"
  OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0 \
    python $J/merge_lens.py --in_dir /data/jlens/qwen35-9b_BASE/$TAG \
      --out $LENTES/lens_$TAG.pt \
      --report_layers 8,12,16,20,24,28,30 --validate 2>&1 | grep -E "^\[disc\]"
done

paso "3/7 · matrices del 2x2: idioma a dominio fijo, dominio a idioma fijo"
OMP_NUM_THREADS=16 python $J/compare_lenses.py --a $LENTES/lens_es_wiki.pt --b $LENTES/lens_en_wiki.pt \
  --etiqueta_a es_wiki --etiqueta_b en_wiki --out /data/jlens/cmp_2x2_idioma_general.json 2>&1 | tail -4
OMP_NUM_THREADS=16 python $J/compare_lenses.py --a $LENTES/lens_es_med.pt --b $LENTES/lens_en_med.pt \
  --etiqueta_a es_med --etiqueta_b en_med --out /data/jlens/cmp_2x2_idioma_medico.json 2>&1 | tail -4
OMP_NUM_THREADS=16 python $J/compare_lenses.py --a $LENTES/lens_es_med.pt --b $LENTES/lens_es_wiki.pt \
  --etiqueta_a es_med --etiqueta_b es_wiki --out /data/jlens/cmp_2x2_dominio_es.json 2>&1 | tail -4
OMP_NUM_THREADS=16 python $J/compare_lenses.py --a $LENTES/lens_en_med.pt --b $LENTES/lens_en_wiki.pt \
  --etiqueta_a en_med --etiqueta_b en_wiki --out /data/jlens/cmp_2x2_dominio_en.json 2>&1 | tail -4

# ------------------------------------------------- cruce vs limite congelado
paso "4/7 · jackknife pareado de top10 y top50 contra el SFT completo"
for ARM in top10 top50; do
  D=/data/jlens/qwen35-9b_v4_${ARM}_1ep/es_med
  [[ -d "$D" ]] || { echo "falta $D, salto"; continue; }
  OMP_NUM_THREADS=32 python $J/compare_ci.py \
    --base /data/jlens/qwen35-9b_BASE/es_med_n100_backup \
    --b /data/jlens/qwen35-9b_v4_1ep/es_med \
    --c "$D" --etiqueta_b full --etiqueta_c "$ARM" \
    --patron "lens_shard[0-9].pt" \
    --out /data/jlens/compare_ci_${ARM}.json 2>&1 | grep -vE "replica" | tail -20
done
cp -f /data/jlens/compare_ci.json /data/jlens/compare_ci_top25.json 2>/dev/null

paso "5/7 · ¿el cruce sigue al limite de congelamiento?"
python $J/cruce_vs_limite.py 2>&1 | tail -15

# ------------------------------------------------------------- experimento MCQ
paso "6/7 · MCQ: ¿considera en silencio la alternativa correcta?"
mkdir -p /data/jlens/mcq && rm -f /data/jlens/mcq/mcq_shard*.jsonl
PIDS=()
for g in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$g python $J/mcq_silencioso.py \
    --lens $LENTES/lens_chatml_mcq.pt --shard "$g/8" \
    > /data/jlens/mcq/shard$g.log 2>&1 &
  PIDS+=($!)
done
FALLOS=0
for i in "${!PIDS[@]}"; do wait "${PIDS[$i]}" || { echo "shard $i FALLO"; FALLOS=$((FALLOS+1)); }; done
echo "shards MCQ con fallo: $FALLOS"

paso "7/7 · analisis del MCQ"
OMP_NUM_THREADS=8 python $J/mcq_analiza.py --in_dir /data/jlens/mcq 2>&1 | tail -45

paso "TERMINADO"
