#!/usr/bin/env bash
# ============================================================
#  cola_preparacion.sh — deja el pool y el ancla listos, EN ORDEN.
#
#  El orden no es preferencia, es dependencia:
#
#    1. CATALOGO     todas las fuentes limpias como registros MCQ estandar.
#                    Hace falta porque para medir la dificultad de un item
#                    primero tiene que existir con su id de pool.
#    2. DIFICULTAD   elicitacion con el CHECKPOINT DE PARTIDA sobre el
#                    catalogo. Mide que acierta YA, y con cuanta confianza.
#                    Va con el ckpt de partida y no con el base a proposito:
#                    lo que interesa no es que la pregunta sea dificil en
#                    abstracto sino que le cueste A ESTE modelo, que es de
#                    donde sale el gradiente.
#    3. POOL         se construye descartando lo que el modelo ya domina.
#                    Solo aqui se sabe que items entran.
#    4. ANCLA        elicitacion con el BASE sobre el pool YA construido.
#                    Tiene que ir despues: el pool trae variantes (shuffle,
#                    noto...) y multiformato que no existen en el catalogo,
#                    y el ancla necesita la distribucion de CADA registro.
#
#  Invertir 3 y 4 obligaria a recomputar el ancla entera al filtrar.
#
#  Uso:
#    export OPENROUTER_API_KEY=...   # para paraphrase/counterfactual del pool
#    nohup bash grpo/cola_preparacion.sh grpo/configs/control.json \
#        > /data/grpo/logs/preparacion.log 2>&1 &
# ============================================================
set -uo pipefail

CFG="${1:-grpo/configs/control.json}"
RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$RAIZ"
source tools/entorno.sh
export HF_HOME=/data/hf_cache
export TOKENIZERS_PARALLELISM=false
mkdir -p /data/grpo/logs

PY=/data/grpo/venv/bin/python
[ -f "$CFG" ] || { echo "✗ no existe $CFG" >&2; exit 1; }
leer() { $PY -c "import json;print(json.load(open('$CFG')).get('$1',''))"; }
CKPT=$(leer modelo); POOL=$(leer pool); ANCLA=$(leer cache_base)
BASE_REPO="${BASE_REPO:-Qwen/Qwen3.5-9B}"
CAT=/data/grpo/catalogo.jsonl
DIF=/data/grpo/dificultad_control.jsonl
MAXCONF="${MAXCONF:-0.90}"
TOTAL="${TOTAL:-16000}"

[ -d "$CKPT" ] || { echo "✗ no existe el checkpoint de partida: $CKPT" >&2; exit 1; }
echo "============================================================"
echo " preparacion GRPO"
echo "   ckpt partida : $CKPT"
echo "   base (ancla) : $BASE_REPO"
echo "   pool         : $POOL"
echo "============================================================"

# ---- helper: elicitacion data-parallel en las 8 GPUs ----------------------
elicita() {  # $1=pool  $2=repo  $3=salida  $4=etiqueta
  local pool="$1" repo="$2" sal="$3" eti="$4"
  if [ -s "$sal" ]; then
    echo ">>> $eti ya existe: $(wc -l < "$sal") distribuciones. Se reutiliza."
    return 0
  fi
  echo ">>> $eti · 8 GPUs data-parallel · $(wc -l < "$pool") items"
  local g
  for g in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$g $PY grpo/precompute_base_letters.py \
      --pool "$pool" --repo "$repo" --shard "$g/8" \
      --salida "${sal%.jsonl}.shard${g}.jsonl" \
      > "/data/grpo/logs/${eti}_s${g}.log" 2>&1 &
  done
  wait
  for g in 0 1 2 3 4 5 6 7; do
    # un shard vacio es el fallo silencioso clasico del cluster: se comprueba
    [ -s "${sal%.jsonl}.shard${g}.jsonl" ] || {
      echo "✗ shard $g de $eti vacio — mira /data/grpo/logs/${eti}_s${g}.log" >&2
      tail -15 "/data/grpo/logs/${eti}_s${g}.log" >&2
      return 1; }
  done
  cat "${sal%.jsonl}".shard*.jsonl > "$sal"
  echo "  ✓ $(wc -l < "$sal") distribuciones -> $sal"
  grep -h "accuracy del base por elicitacion" "/data/grpo/logs/${eti}_s0.log" || true
}

# ---- 1. catalogo ----------------------------------------------------------
echo ""; echo "########## 1/4 CATALOGO ##########  $(date +%H:%M:%S)"
if [ -s "$CAT" ]; then
  echo ">>> catalogo ya existe: $(wc -l < "$CAT") registros"
else
  EXTRA=""; [ -z "${OPENROUTER_API_KEY:-}" ] && EXTRA="--sin_llm"
  $PY grpo/build_grpo_pool.py --catalogo "$CAT" $EXTRA || exit 1
fi

# ---- 2. dificultad --------------------------------------------------------
echo ""; echo "########## 2/4 DIFICULTAD ##########  $(date +%H:%M:%S)"
elicita "$CAT" "$CKPT" "$DIF" "dificultad" || exit 1
$PY - "$DIF" "$MAXCONF" <<'EOF'
import json, math, sys, collections
rs = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
mc = float(sys.argv[2])
ok = triv = 0
bins = collections.Counter()
for r in rs:
    lp = r["logprobs"]; top = max(lp, key=lp.get); conf = math.exp(lp[top])
    acierta = (top == r.get("correct"))
    ok += acierta
    if acierta and conf >= mc:
        triv += 1
    bins[round(conf, 1)] += 1
n = len(rs)
print(f"\n  el checkpoint de partida sobre el catalogo:")
print(f"    accuracy (elicitacion directa, sin CoT) {ok}/{n} = {ok/n:.4f}")
print(f"    triviales (acierta con conf >= {mc})     {triv} = {triv/n:.1%}")
print(f"    -> el pool se quedara con ~{n-triv} items")
print(f"    distribucion de confianza: "
      f"{dict(sorted(bins.items()))}")
EOF

# ---- 3. pool --------------------------------------------------------------
echo ""; echo "########## 3/4 POOL ##########  $(date +%H:%M:%S)"
if [ -s "$POOL" ]; then
  echo ">>> el pool ya existe: $(wc -l < "$POOL") registros. Se reutiliza."
else
  EXTRA=""; [ -z "${OPENROUTER_API_KEY:-}" ] && EXTRA="--sin_llm"
  $PY grpo/build_grpo_pool.py --salida "$POOL" --total "$TOTAL" \
    --dificultad "$DIF" --max_conf "$MAXCONF" $EXTRA || exit 1
fi

# ---- 4. ancla -------------------------------------------------------------
# SIEMPRE contra el BASE, nunca contra el ckpt de partida: el base es el unico
# modelo del proyecto con la calibracion intacta (NLL 0.693 frente a 1.7-3.2).
echo ""; echo "########## 4/4 ANCLA ##########  $(date +%H:%M:%S)"
elicita "$POOL" "$BASE_REPO" "$ANCLA" "ancla" || exit 1

echo ""; echo "============================================================"
echo " LISTO  $(date +%H:%M:%S)"
echo "   pool   $(wc -l < "$POOL") registros"
echo "   ancla  $(wc -l < "$ANCLA") distribuciones"
echo "   siguiente:  bash grpo/launch_grpo.sh $CFG --desde smoke"
echo "============================================================"
echo "FIN_PREPARACION"
