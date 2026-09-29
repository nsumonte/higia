#!/usr/bin/env bash
# ============================================================
#  gen_cot.sh — genera el CoT discriminativo de los MCQ en las 8 GPUs.
#
#  Una instancia de vLLM por GPU (tp=1) y el shard entero entregado de una vez,
#  para que vLLM haga continuous batching. NO es el arnés de eval: aquel va
#  pregunta a pregunta con HF generate y para 13 000 items no termina nunca.
#
#  Usa el venv de ~/eunacom_eval, que es el que tiene vLLM
#  (0.21.1rc1 / torch 2.11.0+cu130). El de higia-uq NO lo tiene.
#
#  Uso:
#    SMOKE=1 bash tools/gen_cot.sh          # 32 items, 1 GPU, para probar
#    nohup bash tools/gen_cot.sh > logs/gen_cot.log 2>&1 &
#
#  Variables:
#    MCQ=data/mcq_limpio.json   fuente ya pasada por contaminacion.py
#    N_MUESTRAS=4               completions por item (rejection sampling)
#    TEMP=0.8                   0 seria determinista y no habria que muestrear
#    NGPU=8
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
VENV=/home/nvidia/eunacom_eval/.venv
PY="$VENV/bin/python"
# El bin/ del venv TIENE que ir al PATH. Llamar a "$VENV/bin/python" por ruta
# directa da los paquetes pero NO pone $VENV/bin en el PATH, y vLLM invoca
# `ninja` como EJECUTABLE para compilar con inductor. Sintoma exacto:
#   FileNotFoundError: [Errno 2] No such file or directory: 'ninja'
#   RuntimeError: Engine core initialization failed
# con el modulo ninja perfectamente instalado en el venv. Costo un smoke.
export PATH="$VENV/bin:$PATH"
export HF_HOME=/data/hf_cache

MCQ="${MCQ:-data/mcq_limpio.json}"
# El profesor. Por defecto el propio base (on-policy). Qwen3.8-27B da 0.9015
# en EUNACOM contra 0.8763 del 9B (McNemar p=0.004), asi que como teacher
# tiene 2.5 puntos de margen REAL sobre el techo del rejection sampling
# on-policy. Sus trazas ademas son mas cortas (p50 649 vs 1768 tokens) y
# cierran el canal en el 99.8% de los casos.
MODELO="${MODELO:-Qwen/Qwen3.5-9B}"
OUT="${OUT:-gen/cot_mcq}"
N_MUESTRAS="${N_MUESTRAS:-4}"
TEMP="${TEMP:-0.8}"
# 6144, no 2048. Con 2048 la tasa de aceptacion fue 0/32 y el desglose lo dejo
# claro: 98 de 128 muestras no llegaban a cerrar </think>. El think del base
# promedia 2758 tokens (medido en M1: think_tok media=2758, p50=1704), asi que
# un tope de 2048 trunca mas de la mitad ANTES de que cierre el canal, y un CoT
# truncado no sirve como target de entrenamiento. Los rechazos eran por
# truncacion, no por razonamiento malo.
MAX_TOKENS="${MAX_TOKENS:-6144}"
# Secuencias EN VUELO por GPU. Este es el paralelismo real: no hacen falta
# hilos de Python, vLLM planifica cientos de secuencias a la vez sobre la misma
# GPU con continuous batching. Subirlo pide mas KV cache; si no cabe, vLLM lo
# recorta solo y lo dice en su log de arranque.
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
NGPU="${NGPU:-7}"   # la 8a GPU queda libre
SMOKE="${SMOKE:-0}"

fail() { echo "✗ $*" >&2; exit 1; }
[ -f "$PY" ] || fail "no existe el python de eunacom_eval: $PY"
[ -f "$MCQ" ] || fail "falta $MCQ. Corre antes:
  python3 tools/fuentes_mcq.py --salida data/mcq_fuentes.json
  python3 tools/contaminacion.py --mcq data/mcq_fuentes.json --escribir_limpio $MCQ"
"$PY" -c "import vllm" 2>/dev/null || fail "el venv de eunacom_eval no tiene vllm"
[ -n "${HF_TOKEN:-}" ] || echo "  ⚠ HF_TOKEN sin setear; si el repo es privado falla"
GPUS=$(nvidia-smi --list-gpus | wc -l)
[ "$GPUS" -ge "$NGPU" ] || fail "se piden $NGPU GPUs y hay $GPUS"
# no pisar una corrida de eval que este usando las GPUs
pgrep -f "eval_accuracy_variantes" >/dev/null && \
  fail "hay evals corriendo. Revisa: ps aux | grep eval_accuracy | grep -v grep"

ARG_LIM=""
if [ "$SMOKE" != "0" ]; then
  NGPU=1; ARG_LIM="--limite 32"; OUT="${OUT}_smoke"
  echo "  ⚠ MODO SMOKE: 32 items en 1 GPU"
fi

N=$("$PY" -c "import json;print(len(json.load(open('$MCQ'))))")
mkdir -p "$(dirname "$OUT")"
echo "==== generacion de CoT · $(date) ===="
echo "  fuente     : $MCQ ($N items)"
echo "  profesor   : $MODELO"
echo "  muestras   : $N_MUESTRAS por item, temp=$TEMP, max_tokens=$MAX_TOKENS"
echo "  GPUs       : $NGPU (una instancia vLLM por GPU, tp=1)"
echo "  en vuelo   : hasta $MAX_NUM_SEQS secuencias por GPU (continuous batching)"
echo "  salida     : ${OUT}_shard<i>.jsonl"
echo

T0=$(date +%s)
pids=()
for g in $(seq 0 $((NGPU-1))); do
  CUDA_VISIBLE_DEVICES=$g "$PY" tools/generar_cot_mcq.py \
      --mcq "$MCQ" --modelo "$MODELO" --shard "${g}/${NGPU}" \
      --n_muestras "$N_MUESTRAS" --temperatura "$TEMP" \
      --max_tokens "$MAX_TOKENS" --max_num_seqs "$MAX_NUM_SEQS" --seleccion "${SELECCION:-mediana}" $ARG_LIM \
      --out "${OUT}_shard${g}.jsonl" > "${OUT}_shard${g}.log" 2>&1 &
  pids+=($!)
done
malos=0
for p in "${pids[@]}"; do wait "$p" || malos=$((malos+1)); done
[ "$malos" -eq 0 ] || echo "  ⚠ $malos de $NGPU shards fallaron — revisa ${OUT}_shard*.log"

cat "${OUT}"_shard*.jsonl > "${OUT}.jsonl" 2>/dev/null
NRES=$(wc -l < "${OUT}.jsonl")
DT=$(( $(date +%s) - T0 ))
echo
echo "==== generado en $((DT/60)) min ===="
echo "  $NRES items aceptados de $N  ($(awk "BEGIN{printf \"%.1f\", 100*$NRES/$N}")%)"
echo "  -> ${OUT}.jsonl"
echo
echo "Siguiente:  python3 tools/construir_corpus_v5.py --cot ${OUT}.jsonl"
