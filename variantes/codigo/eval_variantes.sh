#!/usr/bin/env bash
# ============================================================
#  eval_variantes.sh — evalúa UN modelo en las condiciones de variantes
#                      repartiendo cada condición entre las 8 GPUs
#
#  Esquema: DATA-PARALLEL, un modelo completo por GPU.
#  Se toma una condición a la vez y sus preguntas se parten en 8 shards;
#  cada GPU carga el modelo entero (un 9B cabe en una A100-80GB) y responde
#  su shard. O sea que en todo momento hay 8 preguntas generándose en
#  paralelo, del mismo modelo. NO se usa device_map=auto, que repartiría un
#  modelo entre GPUs en vez de tener 8 modelos independientes.
#
#  Uso:
#    bash tools/eval_variantes.sh <nombre> <repo_o_ckpt> [n_gpus]
#
#  Ej:
#    bash tools/eval_variantes.sh t2_full \
#      /data/higia_train/ckpts/higia_qwen3.5_9b_v4_1ep/checkpoint-0-3732/tfmr
#
#  Para dejarlo corriendo con la sesión cerrada (son ~7.400 generaciones):
#    nohup bash tools/eval_variantes.sh t2_full <ckpt> > logs/t2_full.log 2>&1 &
#    sleep 10 && head -20 logs/t2_full.log
#
#  Variables de entorno útiles:
#    MAX_NEW=2048      tokens de generación (default 2048, ver README)
#    CONDICIONES="noto noto_distractor"    solo algunas condiciones
#    SOLO_FALTANTES=1  salta las condiciones que ya tienen resultado
#    SMOKE=16          solo las primeras 16 preguntas de cada condición
#                      (2 por GPU) para probar que la cadena corre. OJO: es un
#                      PREFIJO del archivo, y como las preguntas vienen
#                      ordenadas por parent_numero queda clusterizado por
#                      especialidad. Sirve para humo, NO para medir.
#    SUBSET=sub200     usa prompts/sub200_<cond>_formatted.json, un subconjunto
#                      representativo y apareado que genera tools/submuestra.py.
#                      Esto SÍ sirve para medir. Escribe en eval_out/sub200/.
#
#  PRESUPUESTO DE RAZONAMIENTO (budget forcing) — ver generar_harness.py
#    THINK_BUDGET=600  TECHO: razona 600 tokens y si no cerró solo, se inyecta
#                      el cierre y responde. Para preguntarle al BASE cuánto
#                      pierde con el presupuesto del SFT.
#    THINK_MIN=1200    PISO: prohíbe cerrar antes de 1200 tokens. Para
#                      preguntarle al SFT si recupera puntos pensando más.
#                      Solo con RESPONSE_FORMAT=native.
#    RESPUESTA_MAX=256 tokens de la fase 2 (la respuesta tras el cierre).
#
#    Cualquiera de los dos añade un sufijo al nombre de salida (_tb600 /
#    _tm1200) para no pisar la corrida sin presupuesto.
# ============================================================
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAIZ="$(dirname "$SCRIPT_DIR")"

# El harness es la copia LOCAL generada, con el corte de bucle de generación.
# El compartido de ~/higia/shared/tools NO se modifica: lo usan higia-uq y
# eunacom_eval, y el parche cambia pred_text y agree_elic_text de toda medición.
# Se regenera con:  python3 tools/generar_harness.py --generar
HARNESS="${HARNESS:-$SCRIPT_DIR/eval_accuracy_variantes.py}"
PROMPTS_DIR="${PROMPTS_DIR:-$RAIZ/prompts}"
OUT_DIR="${OUT_DIR:-$RAIZ/eval_out}"
CONDICIONES="${CONDICIONES:-original shuffle paraphrase noto noto_distractor counterfactual}"
MAX_NEW="${MAX_NEW:-2048}"
SOLO_FALTANTES="${SOLO_FALTANTES:-0}"
SMOKE="${SMOKE:-0}"
SUBSET="${SUBSET:-}"
# SIN_CORTE=1 pasa --sin_corte_bucle al harness: restaura el comportamiento
# previo al parche (genera el bucle completo). Sirve para el antes/despues.
SIN_CORTE="${SIN_CORTE:-0}"
# RESPONSE_FORMAT debe coincidir con el --response_format del entrenamiento:
# markdown = ## Thinking / ## Final Response;  native = canal <think> de Qwen.
# Si no coincide, el parser de texto y el corte de bucle buscan marcas que no
# existen y toda la generacion sale imparseable.
RESPONSE_FORMAT="${RESPONSE_FORMAT:-markdown}"
case "$RESPONSE_FORMAT" in markdown|native) ;; *)
  echo "ERROR: RESPONSE_FORMAT debe ser markdown o native (recibi $RESPONSE_FORMAT)" >&2; exit 1;; esac
# [presupuesto] techo y piso del razonamiento. 0 = desactivado.
THINK_BUDGET="${THINK_BUDGET:-0}"
THINK_MIN="${THINK_MIN:-0}"
RESPUESTA_MAX="${RESPUESTA_MAX:-256}"

NOMBRE="${1:-}"
REPO="${2:-}"
NGPU="${3:-8}"

fail() { echo "✗ $*" >&2; exit 1; }

# ---- guardas: TODO se verifica antes de tomar las GPUs ----
[ -n "$NOMBRE" ] && [ -n "$REPO" ] || fail "uso: bash tools/eval_variantes.sh <nombre> <repo_o_ckpt> [n_gpus]"
[ -f "$HARNESS" ] || fail "no encuentro el harness local: $HARNESS
  generalo con:  python3 tools/generar_harness.py --generar"
grep -q 'corte-de-bucle' "$HARNESS" || fail "$HARNESS no tiene el corte de bucle.
  regeneralo con:  python3 tools/generar_harness.py --generar"
grep -q '\[presupuesto\]' "$HARNESS" || fail "$HARNESS es de antes del presupuesto
  de razonamiento (no conoce --think_budget/--think_min).
  regeneralo con:  python3 tools/generar_harness.py --generar"
command -v nvidia-smi >/dev/null || fail "no hay nvidia-smi en el PATH"

# [presupuesto] se valida aca ademas de en el harness, para no descubrirlo
# despues de repartir 8 GPUs y cargar 8 copias de un 9B.
case "$THINK_BUDGET$THINK_MIN" in *[!0-9]*) fail "THINK_BUDGET/THINK_MIN deben ser enteros";; esac
[ "$THINK_BUDGET" -eq 0 ] || [ "$THINK_BUDGET" -le "$MAX_NEW" ] || \
  fail "THINK_BUDGET=$THINK_BUDGET > MAX_NEW=$MAX_NEW: el techo nunca se alcanzaria"
[ "$THINK_MIN" -eq 0 ] || [ "$RESPONSE_FORMAT" = native ] || \
  fail "THINK_MIN solo funciona con RESPONSE_FORMAT=native (en markdown la
  frontera '## Final Response' es multi-token y el piso no seria exacto)"
[ "$THINK_MIN" -eq 0 ] || [ "$THINK_BUDGET" -eq 0 ] || [ "$THINK_MIN" -lt "$THINK_BUDGET" ] || \
  fail "THINK_MIN=$THINK_MIN >= THINK_BUDGET=$THINK_BUDGET: el piso no cabe bajo el techo"

# [presupuesto] el sufijo evita pisar la corrida sin presupuesto, que puede
# haber costado horas de GPU.
SUFIJO=""
ARG_PRESUP=""
if [ "$THINK_BUDGET" -ne 0 ]; then
  SUFIJO="${SUFIJO}_tb${THINK_BUDGET}"
  # RESPUESTA_MAX tambien va al nombre cuando no es el default: cambia el
  # resultado (si corta la respuesta antes de la conclusion, la elicitacion se
  # lee sobre una frase a medias) y dos corridas que solo difieren en eso NO
  # son la misma medicion.
  [ "$RESPUESTA_MAX" -eq 256 ] || SUFIJO="${SUFIJO}rm${RESPUESTA_MAX}"
  ARG_PRESUP="$ARG_PRESUP --think_budget $THINK_BUDGET --respuesta_max $RESPUESTA_MAX"
fi
if [ "$THINK_MIN" -ne 0 ]; then
  SUFIJO="${SUFIJO}_tm${THINK_MIN}"
  ARG_PRESUP="$ARG_PRESUP --think_min $THINK_MIN"
fi
if [ -n "$SUFIJO" ]; then
  echo "  ⚠ presupuesto de razonamiento activo: la salida va a ${NOMBRE}${SUFIJO}"
  NOMBRE="${NOMBRE}${SUFIJO}"
fi

GPUS_VISTAS=$(nvidia-smi --list-gpus | wc -l)
[ "$GPUS_VISTAS" -ge "$NGPU" ] || fail "se piden $NGPU GPUs y el nodo reporta $GPUS_VISTAS"

python3 -c "import torch, transformers" 2>/dev/null || \
  fail "falta torch/transformers en el venv activo.
  source ~/higia-uq/.venv/bin/activate"

[ -n "${HF_TOKEN:-}" ] || echo "  ⚠ HF_TOKEN no está seteado; si el repo es privado va a fallar"

# checkpoint local o repo del Hub
if [[ "$REPO" == /* ]]; then
  [ -d "$REPO" ] || fail "el checkpoint no existe: $REPO"
  [ -f "$REPO/config.json" ] || fail "$REPO no parece un directorio de transformers (falta config.json)"
fi

# los prompts de cada condición tienen que existir de antemano
PREF="preguntas"
if [ -n "$SUBSET" ]; then PREF="$SUBSET"; fi
FALTAN=""
for cond in $CONDICIONES; do
  [ -f "$PROMPTS_DIR/${PREF}_${cond}_formatted.json" ] || FALTAN="$FALTAN $cond"
done
[ -z "$FALTAN" ] || fail "faltan los prompts de:$FALTAN
  generalos primero:  bash tools/make_prompts.sh <repo_del_tokenizer>
  y si usas SUBSET:   python3 tools/submuestra.py --n 200"

# no pisar otra corrida sobre las mismas GPUs
if pgrep -f "eval_accuracy.py" > /dev/null; then
  fail "ya hay procesos eval_accuracy.py corriendo. Revisa:  ps aux | grep eval_accuracy | grep -v grep"
fi

if [ -n "$SUBSET" ]; then
  OUT_DIR="$OUT_DIR/$SUBSET"
  echo "  subconjunto representativo y apareado: $SUBSET"
fi
if [ "$SMOKE" != "0" ]; then
  OUT_DIR="$OUT_DIR/smoke"
  echo "  ⚠ MODO SMOKE: solo las primeras $SMOKE preguntas por condición"
  echo "    los resultados van a $OUT_DIR y NO sirven para el análisis"
fi
mkdir -p "$OUT_DIR"

echo "==== $NOMBRE · variantes EUNACOM · $(date) ===="
echo "  modelo      : $REPO"
echo "  condiciones : $CONDICIONES"
echo "  GPUs        : $NGPU (un modelo completo por GPU, data-parallel)"
echo "  harness     : $HARNESS"
echo "  max_new     : $MAX_NEW"
echo "  formato     : $RESPONSE_FORMAT"
if [ -n "$SUFIJO" ]; then
  echo "  presupuesto : techo=$THINK_BUDGET piso=$THINK_MIN respuesta_max=$RESPUESTA_MAX"
fi
echo "  salida      : $OUT_DIR"
echo

T0=$(date +%s)
for cond in $CONDICIONES; do
  QJSON="$PROMPTS_DIR/${PREF}_${cond}_formatted.json"
  MERGED="$OUT_DIR/${NOMBRE}__${cond}.jsonl"
  SHARDS="$OUT_DIR/${NOMBRE}__${cond}_shards"

  if [ "$SOLO_FALTANTES" = "1" ] && [ -s "$MERGED" ]; then
    echo "-- $cond: ya existe $MERGED, se salta (SOLO_FALTANTES=1)"
    continue
  fi

  NPREG=$(python3 -c "import json;print(len(json.load(open('$QJSON'))))")
  ARG_N=""
  if [ "$SMOKE" != "0" ]; then ARG_N="--n $SMOKE"; NPREG="$SMOKE"; fi
  ARG_CORTE=""
  if [ "$SIN_CORTE" = "1" ]; then ARG_CORTE="--sin_corte_bucle"; fi
  echo "-- condición $cond · $NPREG preguntas · $(date +%H:%M:%S)"
  mkdir -p "$SHARDS"

  pids=()
  for g in $(seq 0 $((NGPU-1))); do
    OUT="$SHARDS/shard_${g}.jsonl"
    LOG="$SHARDS/shard_${g}.log"
    CUDA_VISIBLE_DEVICES=$g python3 "$HARNESS" \
        --repo "$REPO" \
        --questions "$QJSON" \
        --shard "${g}/${NGPU}" \
        --max_new "$MAX_NEW" \
        --response_format "$RESPONSE_FORMAT" \
        $ARG_PRESUP \
        $ARG_N $ARG_CORTE \
        --out "$OUT" > "$LOG" 2>&1 &
    pids+=($!)
  done

  malos=0
  for pid in "${pids[@]}"; do
    wait "$pid" || malos=$((malos+1))
  done
  if [ $malos -gt 0 ]; then
    echo "  ⚠ $malos de $NGPU shards fallaron — revisa $SHARDS/shard_*.log"
  fi

  cat "$SHARDS"/shard_*.jsonl > "$MERGED" 2>/dev/null
  NRES=$(wc -l < "$MERGED")
  if [ "$NRES" -ne "$NPREG" ]; then
    echo "  ⚠ se esperaban $NPREG resultados y hay $NRES: la condición quedó incompleta"
  fi

  python3 - "$MERGED" "$cond" << 'PY'
import json, sys
path, cond = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
if not rows:
    print(f"  ✗ {cond}: sin resultados"); raise SystemExit
n = len(rows)
acc = sum(r["pred_elicit"] == r["correct"] for r in rows) / n
con_texto = [r for r in rows if r.get("pred_text") is not None]
acc_t = sum(r["pred_text"] == r["correct"] for r in con_texto) / len(con_texto) if con_texto else 0.0
acuerdo = sum(r["pred_text"] == r["pred_elicit"] for r in con_texto) / len(con_texto) if con_texto else 0.0
fin = sum(1 for r in rows if r.get("finished")) / n
print(f"  {cond:16s} n={n:5d}  acc(elicit)={acc:.4f}  acc(texto)={acc_t:.4f}  "
      f"acuerdo={acuerdo:.4f}  finished={fin:.3f}")
# [presupuesto] el largo efectivo del razonamiento, para verificar el techo/piso
tt = sorted(r["think_tokens"] for r in rows if r.get("think_tokens") is not None)
if tt:
    forz = sum(1 for r in rows if r.get("cierre_forzado")) / n
    print(f"  {'':16s}        think_tokens media={sum(tt)/len(tt):.0f} "
          f"p50={tt[len(tt)//2]} p90={tt[int(.9*len(tt))]} max={tt[-1]}  "
          f"cierre_forzado={forz:.3f}")
PY
  echo
done

DT=$(( $(date +%s) - T0 ))
echo "==== $NOMBRE terminado en $((DT/60)) min · $(date) ===="
echo
echo "Para el análisis apareado entre condiciones:"
echo "  python3 tools/resumen_variantes.py --modelos $NOMBRE"
