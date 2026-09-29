#!/usr/bin/env bash
# Cierra los pendientes que necesitan GPU:
#   A) dosis-respuesta de la LECTURA en los cinco arms (accuracy discriminativa)
#   B) la pregunta de la consideracion silenciosa rehecha en formato cloze
set -uo pipefail
cd /home/nvidia/higia
export HF_HOME=/data/hf_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
J=shared/jlens
paso() { echo; echo "############ $(date +%F\ %T) · $* ############"; }

paso "A · dosis-respuesta de la lectura · 5 arms, una GPU cada uno"
# Cada arm con SU lente es_med. La pregunta: ¿se degrada la lectura de conceptos
# medicos de forma monotona con la cantidad de SFT?
declare -a ARMS=(
  "qwen35-9b_BASE:Qwen/Qwen3.5-9B"
  "qwen35-9b_v4_top10_1ep:/data/higia_train/ckpts/higia_qwen3.5_9b_v4_top10_1ep/checkpoint-0-3732/tfmr"
  "qwen35-9b_v4_top25_1ep:/home/nvidia/higia/models/qwen35-9b_v4_top25_1ep/ckpt"
  "qwen35-9b_v4_top50_1ep:/data/higia_train/ckpts/higia_qwen3.5_9b_v4_top50_1ep/checkpoint-0-3732/tfmr"
  "qwen35-9b_v4_1ep:/home/nvidia/higia/models/qwen35-9b_v4_1ep/ckpt"
)
PIDS=(); g=0
for entry in "${ARMS[@]}"; do
  IFS=: read -r SLUG MP <<< "$entry"
  CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=6 python $J/merge_lens.py \
      --in_dir /data/jlens/${SLUG}/es_med \
      --out /data/jlens/lenses/${SLUG}/lens_es_med.pt \
      --model_path "$MP" \
      --report_layers 8,12,16,20,24,28,30 --validate \
      > /data/jlens/dosis_${SLUG}.log 2>&1 &
  PIDS+=($!); g=$((g+1))
done
for i in "${!PIDS[@]}"; do wait "${PIDS[$i]}" || echo "arm $i FALLO"; done
echo "--- accuracy discriminativa por arm ---"
for entry in "${ARMS[@]}"; do
  IFS=: read -r SLUG MP <<< "$entry"
  echo "== $SLUG"; grep -E "^\[disc\] L" /data/jlens/dosis_${SLUG}.log 2>/dev/null
done

paso "B · consideracion silenciosa en formato cloze"
OUT=/data/jlens/cloze; mkdir -p $OUT; rm -f $OUT/cloze_shard*.jsonl
PIDS=()
for g in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$g python $J/cloze_silencioso.py --shard "$g/8" --out_dir $OUT \
    > $OUT/shard$g.log 2>&1 &
  PIDS+=($!)
done
for i in "${!PIDS[@]}"; do wait "${PIDS[$i]}" || echo "shard $i FALLO"; done
echo "items: $(cat $OUT/cloze_shard*.jsonl 2>/dev/null | wc -l)"
OMP_NUM_THREADS=8 python $J/mcq_analiza.py --in_dir $OUT --patron "cloze_shard*.jsonl" \
  --out $OUT/cloze_resumen.json 2>&1 | grep -E "^\[mcq\]" || true

paso "TERMINADO"
