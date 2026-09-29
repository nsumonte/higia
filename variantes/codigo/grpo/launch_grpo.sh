#!/usr/bin/env bash
# ============================================================
#  launch_grpo.sh — lanza un run de GRPO completo, en orden y con puertas.
#
#  ORDEN OBLIGATORIO, y cada paso es una puerta al siguiente:
#
#    0. entorno            /data para todo lo pesado, cache de vLLM fuera de /
#    1. pool               grpo/build_grpo_pool.py, si no existe
#    2. ancla del base     precompute_base_letters.py, 8 GPUs data-parallel
#    3. SMOKE              1 GPU, full-parameter, 20 steps.  NUNCA se salta.
#    4. run                torchrun 8 GPUs, DeepSpeed ZeRO-2
#    5. evaluacion         eval_grpo.py sobre los checkpoints guardados
#
#  El smoke no es un tramite. Es donde se mide la tasa de cierre de </think>
#  y se FIJA el presupuesto de generacion de ESTE checkpoint. Un presupuesto
#  corto no produce trazas cortas, produce trazas rotas: con 2048 la aceptacion
#  del proyecto fue 0/32 porque el 77 % de las muestras no cerraba el canal.
#
#  Uso:
#    bash grpo/launch_grpo.sh grpo/configs/control.json
#    bash grpo/launch_grpo.sh grpo/configs/control.json --desde smoke
#    bash grpo/launch_grpo.sh grpo/configs/v9.json --solo_smoke
# ============================================================
set -euo pipefail

CFG="${1:-}"
shift || true
DESDE="pool"
SOLO_SMOKE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --desde) DESDE="$2"; shift 2 ;;
    --solo_smoke) SOLO_SMOKE=1; shift ;;
    *) echo "✗ argumento desconocido: $1" >&2; exit 1 ;;
  esac
done

if [ -z "$CFG" ] || [ ! -f "$CFG" ]; then
  echo "✗ uso: bash grpo/launch_grpo.sh <config.json> [--desde pool|ancla|smoke|run] [--solo_smoke]" >&2
  exit 1
fi

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$RAIZ"

# ---------- 0. entorno ----------------------------------------------------
# misma regla que tools/entorno.sh: /data para lo pesado, / se llena.
# La cache de vLLM crecio una vez hasta 89G en / y mato tres colas enteras
# escribiendo ficheros vacios sin dar error.
source tools/entorno.sh
# OJO AL ORDEN: `tools/entorno.sh` antepone el venv de EVALUACION al PATH, que
# no tiene TRL ni DeepSpeed. Se pone el de entrenamiento DESPUES para que gane;
# si no, `torchrun` resuelve al interprete equivocado y los 8 procesos mueren
# con "TRL no esta instalado" (pasado el 2026-09-09).
export VENV_GRPO=/data/grpo/venv
export PATH="$VENV_GRPO/bin:$PATH"
export HF_HOME=/data/hf_cache
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=online
export WANDB_PROJECT=higia-grpo
mkdir -p /data/grpo/ckpts /data/grpo/logs

: "${HF_TOKEN:?falta HF_TOKEN en el entorno}"
if [ -z "${OPENROUTER_API_KEY:-}" ]; then
  echo "· OPENROUTER_API_KEY no esta: si hay que construir el pool, sera --sin_llm"
fi

PY="${PY:-$VENV_GRPO/bin/python}"
TORCHRUN="$VENV_GRPO/bin/torchrun"
[ -x "$PY" ] || { echo "✗ no existe $PY — crea el entorno con grpo/crear_entorno.sh" >&2; exit 1; }
$PY -c "import trl, deepspeed, vllm, fla" 2>/dev/null || {
  echo "✗ $PY no tiene trl/deepspeed/vllm/flash-linear-attention" >&2
  echo "  crealo con: bash grpo/crear_entorno.sh" >&2; exit 1; }
leer() { $PY -c "import json,sys;print(json.load(open('$CFG')).get('$1',''))"; }
RUN=$(leer run_name);  MODELO=$(leer modelo)
POOL=$(leer pool);     ANCLA=$(leer cache_base)
SALIDA=$(leer salida)
LOG=/data/grpo/logs/${RUN}.log

[ -n "$RUN" ] && [ -n "$MODELO" ] || { echo "✗ config sin run_name o modelo" >&2; exit 1; }
[ -d "$MODELO" ] || { echo "✗ el checkpoint de inicio no existe: $MODELO" >&2; exit 1; }

# EOS: sin los tokens de fin de turno hay bucles infinitos de generacion.
# NO se hardcodean: (248044, 248046) son de Qwen3.5 y con un Llama —cuyo fin de
# turno es <|eot_id|>=128009— la guarda abortaba un modelo perfectamente sano.
# Se derivan del tokenizer del propio modelo; `EOS_REQUERIDO=a,b` los fuerza.
$PY - "$MODELO" "${EOS_REQUERIDO:-}" <<'EOF'
import json, os, sys
d, forz = sys.argv[1], sys.argv[2]
p = os.path.join(d, "generation_config.json")
eos = (json.load(open(p)).get("eos_token_id") if os.path.exists(p) else None)
eos = eos if isinstance(eos, list) else ([eos] if eos else [])

if forz:
    req = [int(x) for x in forz.replace(",", " ").split()]
else:
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(d)
    req = [tk.eos_token_id]
    # el token de fin de TURNO puede no ser el eos del tokenizer (Llama:
    # eos=<|eot_id|> pero tambien existe <|end_of_text|>; Qwen: <|im_end|>)
    for marca in ("<|im_end|>", "<|eot_id|>", "<|end_of_text|>", "<|endoftext|>"):
        i = tk.convert_tokens_to_ids(marca)
        if isinstance(i, int) and i >= 0 and i not in req:
            req.append(i)
    req = [i for i in req if i is not None]

falta = [t for t in req if t not in eos]
if falta:
    raise SystemExit(f"✗ {p}: faltan eos_token_id {falta} (hay {eos}).\n"
                     f"  Sin ellos el modelo no para de generar.")
print(f"  ✓ EOS correcto: {eos}  (requeridos {req})")
EOF

echo "============================================================"
echo " GRPO · $RUN"
echo "   modelo : $MODELO"
echo "   pool   : $POOL"
echo "   desde  : $DESDE"
echo "   log    : $LOG"
echo "============================================================"

orden() { case "$1" in pool) echo 1;; ancla) echo 2;; smoke) echo 3;; run) echo 4;; *) echo 9;; esac; }
DESDE_N=$(orden "$DESDE")
[ "$DESDE_N" = 9 ] && { echo "✗ --desde invalido: $DESDE" >&2; exit 1; }

# ---------- 1. pool -------------------------------------------------------
if [ "$DESDE_N" -le 1 ]; then
  if [ -s "$POOL" ]; then
    echo ">>> [1/5] pool ya existe: $(wc -l < "$POOL") registros. Se reutiliza."
  else
    echo ">>> [1/5] construyendo el pool"
    EXTRA=""; [ -z "${OPENROUTER_API_KEY:-}" ] && EXTRA="--sin_llm"
    $PY grpo/build_grpo_pool.py --salida "$POOL" $EXTRA 2>&1 | tee -a "$LOG"
  fi
fi

# ---------- 2. ancla del base --------------------------------------------
# SIEMPRE contra Qwen/Qwen3.5-9B, nunca contra el checkpoint de inicio: el base
# es el unico modelo del proyecto con la calibracion intacta (NLL 0.693).
if [ "$DESDE_N" -le 2 ]; then
  if [ -s "$ANCLA" ]; then
    echo ">>> [2/5] ancla ya existe: $(wc -l < "$ANCLA") distribuciones."
  else
    echo ">>> [2/5] precomputando pi_base(letra|x) · 8 GPUs data-parallel"
    for g in 0 1 2 3 4 5 6 7; do
      CUDA_VISIBLE_DEVICES=$g $PY grpo/precompute_base_letters.py \
        --pool "$POOL" --shard "$g/8" --repo Qwen/Qwen3.5-9B \
        --salida "${ANCLA%.jsonl}.shard${g}.jsonl" \
        > "/data/grpo/logs/ancla_s${g}.log" 2>&1 &
    done
    wait
    for g in 0 1 2 3 4 5 6 7; do
      s="${ANCLA%.jsonl}.shard${g}.jsonl"
      [ -s "$s" ] || { echo "✗ shard $g vacio — mira /data/grpo/logs/ancla_s${g}.log" >&2; exit 1; }
    done
    cat "${ANCLA%.jsonl}".shard*.jsonl > "$ANCLA"
    echo "  ✓ $(wc -l < "$ANCLA") distribuciones -> $ANCLA"
  fi
fi

# ---------- 3. SMOKE ------------------------------------------------------
# 1 GPU, full-parameter (NUNCA LoRA: validar con LoRA algo que correra full es
# validar otra cosa), 20 steps, 200 prompts. Mide la tasa de cierre y fija el
# presupuesto de generacion de ESTE checkpoint.
if [ "$DESDE_N" -le 3 ]; then
  # El smoke va sobre las 8 GPUs, no sobre una: un 9B FULL-PARAMETER no cabe
  # en una A100-80GB (18 GB de pesos + 18 de gradientes + 72 de estados Adam
  # fp32 = 108 GB). Lo que lo mantiene barato es el subconjunto de 200 prompts
  # y los 20 steps, no recortar GPUs. Y sigue siendo full-parameter: validar
  # con LoRA algo que correra full es validar otra cosa.
  echo ">>> [3/5] SMOKE · 8 GPUs · full-parameter · 200 prompts · $($PY -c "import json;print(json.load(open('$CFG')).get('pasos_smoke',20))") steps"
  "$TORCHRUN" --nproc_per_node 8 --master_port "${MASTER_PORT:-29517}" \
    grpo/run_grpo.py --config "$CFG" --smoke \
    --deepspeed grpo/ds_zero2.json 2>&1 | tee -a "$LOG"
  MET="$SALIDA/$RUN/metricas.jsonl"
  if [ -s "$MET" ]; then
    $PY - "$MET" "$CFG" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
cfg = json.load(open(sys.argv[2]))
if not rows:
    raise SystemExit("✗ el smoke no dejo metricas")
ult = rows[-min(10, len(rows)):]
def med(k):
    v = [r[k] for r in ult if r.get(k) == r.get(k) and r.get(k) is not None]
    return sum(v) / len(v) if v else float("nan")
cierre, parseo = med("batch/tasa_cierre_think"), med("batch/tasa_parseo")
think, esp = med("batch/think_tokens_medio"), med("batch/frac_espanol")
colaps = med("grupo/frac_colapsados")
print(f"\n  SMOKE · cierre </think> {cierre:.3f} · parseo {parseo:.3f} · "
      f"think medio {think:.0f} tok · español {esp:.3f} · "
      f"grupos colapsados {colaps:.3f}")

# LA PUERTA JUZGA UNA FOTO; EL TRIPWIRE JUZGA LA CURVA.
# El 0.85 del brief es un tripwire de parseo TRAS EL STEP 30, no una condicion
# de largada. Un checkpoint que razona largo empieza por debajo por definicion
# —`control` tiene p50 1796 tokens de think en EUNACOM— y eso no dice todavia
# si el presupuesto es corto o si la penalizacion de exceso lo va a corregir.
# Solo se aborta ante un valor que no puede mejorar solo.
ab = cfg.get("cierre_abortar", 0.70)
av = cfg.get("cierre_aviso", 0.85)
if cierre < ab:
    raise SystemExit(
        f"\n✗ tasa de cierre {cierre:.3f} < {ab}.\n"
        f"  Eso no es un init que razona largo: es un presupuesto\n"
        f"  ({cfg['max_completion_length']}) que rompe mas de un tercio de las\n"
        f"  trazas. Subelo y repite el smoke.")
if cierre < av:
    print(f"\n⚠ cierre {cierre:.3f} por debajo de {av}, pero SE LANZA.\n"
          f"  Es lo esperable en el step 0 con un init que razona largo. Lo que\n"
          f"  decide es la tendencia: el tripwire para el run si en el step "
          f"{cfg.get('cierre_paso_juicio',60)}\n"
          f"  la tasa no ha subido, y ahi se escala el presupuesto reanudando\n"
          f"  desde el ultimo checkpoint (~10 h gastadas en saberlo, no 22 h\n"
          f"  por run en asumirlo).")
if esp == esp and esp < 0.95 and not cfg.get("prefill"):
    print(f"\n⚠ español {esp:.3f} sin prefill. El idioma se decide en los "
          f"primeros\n  tokens: pedirlo en la instruccion dio 114/128 trazas en "
          f"ingles, el\n  prefill dio 0/200. Pon \"prefill\": \"Analicemos este "
          f"caso paso a paso.\"")
print("  ✓ smoke verde")
EOF
  else
    echo "✗ el smoke no escribio metricas — revisa $LOG" >&2; exit 1
  fi
fi
[ "$SOLO_SMOKE" = 1 ] && { echo ">>> --solo_smoke: parando aqui."; exit 0; }

# ---------- 4. run, POR SEGMENTOS con puerta de canarios ------------------
# El pool es 68 % elegir-letra. `v7` enseño lo que eso le puede hacer a la
# generacion abierta: DisTEMIST 0.492 -> 0.156 (-68 %) mientras el accuracy en
# EUNACOM apenas caia 1.1 puntos. Ese daño NO lo detecta el accuracy, asi que
# se mide DURANTE el run: descubrirlo en el paso 400 es haber quemado el run.
#
# El run se parte en segmentos y entre medias corren los canarios sobre el
# ultimo checkpoint. Si la caida supera el umbral, se PARA aqui.
# Sin los dos puntos a proposito: `${X:-def}` sustituye el default tambien
# cuando X esta VACIA, asi que `CANARIOS=""` no desactivaba las puertas —
# medido el 2026-09-17: tomo la linea base igualmente y gasto GPU en un
# fichero que nadie iba a leer. `${X-def}` solo sustituye si no existe.
CANARIOS="${CANARIOS-100 200}"
UMBRAL_CANARIO="${UMBRAL_CANARIO:-0.25}"
MAXSTEPS=$($PY -c "import json;print(json.load(open('$CFG')).get('max_steps',400))")

if [ "$DESDE_N" -le 4 ]; then
  # baseline: los canarios sobre el checkpoint DE PARTIDA, antes de tocar nada.
  # Sin el, un F1 bajo en el paso 100 no dice si lo rompio el RL o ya venia asi.
  BASE_JSON=/data/grpo/canarios/${RUN}_baseline/resumen.json
  # Sin cortes de canario no hay nada que comparar contra la base: tomarla
  # cuesta ~1 h de GPU para un fichero que no lee nadie. Se salta.
  if [ -z "$CANARIOS" ]; then
    echo ">>> [4/5] CANARIOS='' -> sin puertas de generacion abierta."
    echo "    El run NO vigila ese eje. Anotarlo al leer los resultados."
  elif [ ! -s "$BASE_JSON" ]; then
    echo ">>> [4/5] canarios BASELINE sobre el checkpoint de partida"
    bash grpo/canarios.sh "$MODELO" "${RUN}_baseline" 2>&1 | tee -a "$LOG"
  else
    echo ">>> [4/5] baseline de canarios ya existe"
  fi

  PREV=""
  for CORTE in $CANARIOS $MAXSTEPS; do
    [ "$CORTE" -gt "$MAXSTEPS" ] && continue
    echo ""; echo ">>> entrenando hasta el paso $CORTE · 8 GPUs · ZeRO-2 · full-parameter"
    # Se reanuda si hay CUALQUIER checkpoint, no solo a partir del segundo
    # segmento. La version anterior solo pasaba --reanudar cuando PREV estaba
    # puesto, asi que al relanzar tras una parada el primer segmento empezaba
    # DE CERO ignorando los checkpoints en disco: medido el 2026-09-10, se
    # repitieron 50 pasos (~8 h) sin darse cuenta hasta mirar los `step` del
    # log de metricas.
    RE=""
    if ls -d "$SALIDA/$RUN"/checkpoint-* >/dev/null 2>&1; then
      RE="--reanudar auto"
      echo "    hay checkpoints en disco -> se reanuda desde el ultimo"
    fi
    "$TORCHRUN" --nproc_per_node 8 --master_port "${MASTER_PORT:-29517}" \
      grpo/run_grpo.py --config "$CFG" --hasta "$CORTE" $RE \
      --deepspeed grpo/ds_zero2.json 2>&1 | tee -a "$LOG"
    PREV="$CORTE"
    [ "$CORTE" = "$MAXSTEPS" ] && break

    CK=$(ls -d "$SALIDA/$RUN"/checkpoint-* 2>/dev/null | sort -V | tail -1)
    [ -n "$CK" ] || { echo "✗ no hay checkpoint tras el paso $CORTE" >&2; exit 1; }
    echo ""; echo ">>> PUERTA DE CANARIOS en el paso $CORTE ($CK)"
    if ! bash grpo/canarios.sh "$CK" "${RUN}_step${CORTE}" \
           --comparar "$BASE_JSON" --umbral "$UMBRAL_CANARIO" 2>&1 | tee -a "$LOG"; then
      echo "" | tee -a "$LOG"
      echo "✗✗ RUN DETENIDO en el paso $CORTE por daño a la generacion abierta." | tee -a "$LOG"
      echo "   El checkpoint esta en $CK; nada se ha borrado." | tee -a "$LOG"
      echo "   Siguiente paso: añadir la tarea de QA abierto (T6, claims" | tee -a "$LOG"
      echo "   atomicos con MedQuad + ChatDoctor) y relanzar." | tee -a "$LOG"
      exit 3
    fi
  done
fi

# ---------- 5. evaluacion -------------------------------------------------
echo ">>> [5/5] evaluacion de los checkpoints guardados"
bash grpo/eval_grpo.sh "$CFG" 2>&1 | tee -a "$LOG"

echo "FIN_GRPO_${RUN}"
