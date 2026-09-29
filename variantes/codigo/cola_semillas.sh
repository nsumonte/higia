#!/usr/bin/env bash
# ============================================================
#  cola_semillas.sh — la barra de error de las evaluaciones recientes.
#
#  CareQA: 5 BARAJADOS de alternativas (semillas 1-5), igual que EUNACOM. La
#  generacion es greedy, asi que el orden de las opciones es la unica fuente de
#  variacion — y en EUNACOM basta para mover medio punto el accuracy.
#
#  NUBes: 3 REDACCIONES del prompt, no semillas. Greedy y sin alternativas que
#  barajar: una semilla no cambiaria ni un token. Lo que puede estar sosteniendo
#  el resultado es como esta pedido, y eso es lo que hay que variar.
#
#  *TEMIST: NO se repite. La comparacion contra el base ya salio nula porque
#  agota los 8192 tokens sin cerrar el canal en 246 de 250 documentos; repetirla
#  con otra semilla da lo mismo. Lo que la arreglaria es forzar el cierre con
#  --think_budget, que es otro experimento.
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
VENV=/home/nvidia/eunacom_eval/.venv
export PATH="$VENV/bin:$PATH" HF_HOME=/data/hf_cache
PY="$VENV/bin/python"
NGPU=7

declare -a NOM=(eu_base control d03 v9)
declare -a REPO=("Qwen/Qwen3.5-9B" /data/higia_train/vllm/control \
                 /data/higia_train/vllm/d03 /data/higia_train/vllm/v9_top25)

T0=$(date +%s)
echo "######## 1/3 · CareQA, 5 barajados ########"
for s in 1 2 3 4 5; do
  Q="prompts/careqaS${s}_original_formatted.json"
  for k in "${!NOM[@]}"; do
    n="${NOM[$k]}"; t0=$(date +%s); pids=()
    for g in $(seq 0 $((NGPU-1))); do
      CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_vllm.py --repo "${REPO[$k]}" \
        --questions "$Q" --out "eval_out/vllm/${n}__careqaS${s}.s${g}.jsonl" \
        --shard "${g}/${NGPU}" --max_new 4096 --response_format native \
        > "eval_out/vllm/${n}_careqaS${s}_${g}.log" 2>&1 &
      pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || true; done
    cat eval_out/vllm/${n}__careqaS${s}.s*.jsonl > "eval_out/vllm/${n}__careqaS${s}.jsonl" 2>/dev/null
    echo "  s${s}/${n}: $(wc -l < eval_out/vllm/${n}__careqaS${s}.jsonl) · $((($(date +%s)-t0)/60)) min"
  done
done

echo "######## 2/3 · NUBes, variantes 2 y 3 de prompt ########"
declare -a NN=(base control d03 v9)
for v in 2 3; do
  for k in "${!NN[@]}"; do
    n="${NN[$k]}"; t0=$(date +%s); pids=()
    for g in $(seq 0 $((NGPU-1))); do
      CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_nubes.py --repo "${REPO[$k]}" \
        --variante "$v" --shard "${g}/${NGPU}" \
        --salida "eval_out/nubes/${n}_v${v}.s${g}.jsonl" \
        > "logs/nubes_${n}_v${v}_s${g}.log" 2>&1 &
      pids+=($!)
    done
    for p in "${pids[@]}"; do wait "$p" || true; done
    cat eval_out/nubes/${n}_v${v}.s*.jsonl > "eval_out/nubes/${n}_v${v}.jsonl" 2>/dev/null
    echo "  v${v}/${n}: $(wc -l < eval_out/nubes/${n}_v${v}.jsonl) · $((($(date +%s)-t0)/60)) min"
  done
done

echo "######## 3/3 · TABLA RESUMEN ########"
echo "==== total $((($(date +%s)-T0)/60)) min ===="
"$PY" tools/calibracion.py "eval_out/vllm/*__careqaS?.jsonl"
"$PY" tools/nubes_resumen.py
"$PY" tools/tabla_resumen.py
echo "FIN_SEMILLAS"
