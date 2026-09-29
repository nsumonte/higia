#!/usr/bin/env bash
# ============================================================
#  cola_vllm_variantes.sh — 3 modelos x 6 condiciones con vLLM.
#
#  Modelos:  base Qwen3.5-9B · v5 full 3 epocas · v5 top25 2a epoca
#  Condiciones: original shuffle paraphrase noto noto_distractor counterfactual
#
#  = 18 corridas de ~1229 preguntas. Con el arnes HF (una generacion cada vez)
#  serian dias; con vLLM, ~1 h en total.
#
#  CALIBRACION PRIMERO, Y BLOQUEANTE
#  ---------------------------------
#  La primera celda que se corre es base/original, cuyo valor con el arnes HF
#  es 0.8836. Si vLLM no lo reproduce dentro de +-0.015, el script ABORTA sin
#  correr las otras 17: un arnes que no reproduce lo conocido no sirve para
#  producir lo desconocido, y todas las comparaciones del proyecto (top25
#  0.8153, full v4 0.7836, los merges) salen del arnes HF.
#
#  Las 6 condiciones se pasan en UNA invocacion por shard: el modelo se carga
#  una vez y se recorren todas.
#
#  Uso:  nohup bash tools/cola_vllm_variantes.sh > logs/vllm_variantes.log 2>&1 &
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
PY=/home/nvidia/eunacom_eval/.venv/bin/python
VENV=/home/nvidia/eunacom_eval/.venv
export PATH="$VENV/bin:$PATH"      # vLLM invoca `ninja` como ejecutable
export HF_HOME=/data/hf_cache
export HF_TOKEN="${HF_TOKEN:-${TOKEN_POR_ENTORNO}}"

CONDS="original shuffle paraphrase noto noto_distractor counterfactual"
NGPU=8
MAX_NEW="${MAX_NEW:-4096}"
OUT=eval_out/vllm
mkdir -p "$OUT"

# --- espera a que se liberen las GPUs. ESPERAR=0 si ya estan libres. ---
# El patron cubre tambien los finales por fallo: un waiter que solo reconoce el
# camino feliz se queda colgado con las 8 GPUs libres si la fase anterior muere
# o se mata a mano, que es exactamente lo que paso una vez.
if [ "${ESPERAR:-1}" = "1" ]; then
  IDLOG=logs/eval_v5_top25_ep12.log
  FIN='curva de epocas terminada|shards fallaron|Traceback'
  echo "== esperando a que termine la curva de epocas =="
  until [ -f "$IDLOG" ] && grep -qE "$FIN" "$IDLOG" 2>/dev/null; do sleep 60; done
  echo "== libre · $(date) =="
  sleep 120
fi

corre() {   # corre <nombre> <repo>
  local NOM="$1" REPO="$2"
  local QS="" OS=""
  for c in $CONDS; do
    QS="$QS prompts/preguntas_${c}_formatted.json"
    OS="$OS $OUT/${NOM}__${c}.SHARD.jsonl"
  done
  echo
  echo "######################################################################"
  echo "# $NOM · $REPO"
  echo "######################################################################"
  local pids=()
  for g in $(seq 0 $((NGPU-1))); do
    local OSG="${OS//.SHARD./.s${g}.}"
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_vllm.py \
        --repo "$REPO" --questions $QS --out $OSG \
        --shard "${g}/${NGPU}" --max_new "$MAX_NEW" \
        --response_format native > "$OUT/${NOM}_shard${g}.log" 2>&1 &
    pids+=($!)
  done
  local malos=0
  for p in "${pids[@]}"; do wait "$p" || malos=$((malos+1)); done
  [ "$malos" -eq 0 ] || echo "  ⚠ $malos de $NGPU shards fallaron — ver $OUT/${NOM}_shard*.log"

  for c in $CONDS; do
    cat "$OUT/${NOM}__${c}".s*.jsonl > "$OUT/${NOM}__${c}.jsonl" 2>/dev/null
    "$PY" - "$OUT/${NOM}__${c}.jsonl" "$c" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
if not rows:
    print(f"  ✗ {sys.argv[2]}: sin resultados"); raise SystemExit
n = len(rows)
acc = sum(r["pred_elicit"] == r["correct"] for r in rows) / n
ct = [r for r in rows if r.get("pred_text") is not None]
at = sum(r["pred_text"] == r["correct"] for r in ct) / len(ct) if ct else 0.0
ag = sum(r["pred_text"] == r["pred_elicit"] for r in ct) / len(ct) if ct else 0.0
fin = sum(1 for r in rows if r.get("finished")) / n
print(f"  {sys.argv[2]:18s} n={n:5d}  acc(elicit)={acc:.4f}  acc(texto)={at:.4f}  "
      f"acuerdo={ag:.4f}  finished={fin:.3f}")
PY
  done
}

T0=$(date +%s)
# SALTAR_BASE=1 reutiliza una corrida previa del base (y su calibracion) en vez
# de repetir 6 condiciones ya medidas.
if [ "${SALTAR_BASE:-0}" != "1" ]; then
  corre vllm_base Qwen/Qwen3.5-9B
fi

# --- guarda de calibracion: sin esto, los otros 2 modelos no se corren ---
CAL=$("$PY" -c "
import json
R=[json.loads(l) for l in open('$OUT/vllm_base__original.jsonl') if l.strip()]
print('%.4f'%(sum(r['ok'] for r in R)/len(R)) if R else '0')")
echo
echo "== CALIBRACION: vLLM base/original = $CAL   (arnes HF = 0.8836) =="
OKCAL=$("$PY" -c "print(1 if abs($CAL-0.8836)<=0.015 else 0)")
if [ "$OKCAL" != "1" ]; then
  echo "✗ el arnes vLLM NO reproduce el valor conocido. ABORTO."
  echo "  Un arnes que no reproduce lo conocido no sirve para producir lo desconocido."
  echo "  Revisa build_letter_ids / allowed_token_ids / el formato del prompt."
  exit 1
fi
echo "✓ calibracion OK, sigo con los otros dos modelos"

# Los checkpoints del trainer NO son cargables por vLLM: guarda solo el modelo
# de lenguaje (427 tensores `model.*`, config sin `architectures`) y vLLM
# infiere Qwen3_5TextModel, que no soporta. tools/ckpt_para_vllm.py los
# convierte a la forma multimodal del repo base. Verificado: los 427 tensores
# quedan BIT A BIT identicos y los configs resuelven igual.
corre vllm_v5_full_ep3   /data/higia_train/vllm/v5_full_ep3
corre vllm_v5_top25_ep2  /data/higia_train/vllm/v5_top25_ep2

echo
echo "==== matriz terminada en $((($(date +%s)-T0)/60)) min · $(date) ===="
