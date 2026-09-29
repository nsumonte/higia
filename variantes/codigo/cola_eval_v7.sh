#!/usr/bin/env bash
# ============================================================
#  cola_eval_v7.sh — evalua el top25 sobre v7 en las 6 condiciones.
#
#  Espera por el MARCADOR DEL LOG del entrenamiento, no por la ausencia de un
#  proceso: `pgrep -f <patron>` empareja tambien con el shell que creo este
#  script (su linea de comando contiene el texto entero), y eso ya provoco un
#  bloqueo permanente con las 8 GPUs libres. El patron cubre tambien los
#  finales por fallo.
#
#  Usa el arnes vLLM, que es ~20x mas rapido que el HF y esta calibrado
#  (base/original: vLLM 0.8812 vs HF 0.8836). Los checkpoints del trainer NO
#  son cargables por vLLM tal cual: hay que convertirlos con ckpt_para_vllm.py.
#
#  Salida en eval_out/vllm/, comparable con la matriz 3x6 ya medida:
#      base 0.8812 · v5_full_ep3 0.8438 · v5_top25_ep2 0.8649
#
#  Uso: nohup bash tools/cola_eval_v7.sh > logs/cola_eval_v7.log 2>&1 &
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
PY=/home/nvidia/eunacom_eval/.venv/bin/python
export PATH=/home/nvidia/eunacom_eval/.venv/bin:$PATH   # vLLM invoca `ninja`
export HF_HOME=/data/hf_cache
export HF_TOKEN="${HF_TOKEN:-${TOKEN_POR_ENTORNO}}"

TLOG=/home/nvidia/higia/shared/train_logs/v7_top25_2ep.log
CKDIR=/data/higia_train/ckpts/higia_qwen3.5_9b_v7_top25_2ep_native
CONDS="original shuffle paraphrase noto noto_distractor counterfactual"

echo "== esperando a que termine el entrenamiento =="
until grep -qE "Entrenamiento completado|Traceback|CUDA out of memory|Killed" "$TLOG" 2>/dev/null; do
  sleep 120
done
if ! grep -q "Entrenamiento completado" "$TLOG" 2>/dev/null; then
  echo "✗ el entrenamiento NO termino bien; no evaluo."
  tail -6 "$TLOG"; exit 1
fi
echo "== entrenamiento terminado · $(date) =="
sleep 120     # que suelten la VRAM

# checkpoint de fin de la ultima epoca = el de ctime mas reciente
CK=$(ls -dt "$CKDIR"/checkpoint-*/ 2>/dev/null | head -1)
[ -n "$CK" ] || { echo "✗ no hay checkpoints en $CKDIR"; exit 1; }
echo "== checkpoint: $CK =="

echo
echo "### 1/3 · conversion para vLLM"
source ~/higia-uq/.venv/bin/activate
python3 tools/ckpt_para_vllm.py --ckpt "${CK}tfmr" \
    --salida /data/higia_train/vllm/v7_top25_ep2 --force || exit 1
deactivate 2>/dev/null || true

echo
echo "### 2/3 · las 6 condiciones (8 GPUs, un modelo por GPU)"
OUT=eval_out/vllm; mkdir -p "$OUT"
QS=""; OS=""
for c in $CONDS; do
  QS="$QS prompts/preguntas_${c}_formatted.json"
  OS="$OS $OUT/vllm_v7_top25__${c}.SHARD.jsonl"
done
pids=()
for g in $(seq 0 7); do
  OSG="${OS//.SHARD./.s${g}.}"
  CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_vllm.py \
      --repo /data/higia_train/vllm/v7_top25_ep2 \
      --questions $QS --out $OSG --shard "${g}/8" \
      --max_new 4096 --response_format native \
      > "$OUT/vllm_v7_top25_shard${g}.log" 2>&1 &
  pids+=($!)
done
malos=0; for p in "${pids[@]}"; do wait "$p" || malos=$((malos+1)); done
[ "$malos" -eq 0 ] || echo "  ⚠ $malos de 8 shards fallaron — ver $OUT/vllm_v7_top25_shard*.log"

echo
echo "### 3/3 · resultados contra la matriz ya medida"
for c in $CONDS; do
  cat "$OUT/vllm_v7_top25__${c}".s*.jsonl > "$OUT/vllm_v7_top25__${c}.jsonl" 2>/dev/null
done
source ~/higia-uq/.venv/bin/activate
python3 - <<'PY'
import json, os
M=[("base","vllm_base"),("v5_full_ep3","vllm_v5_full_ep3"),
   ("v5_top25_ep2","vllm_v5_top25_ep2"),("v7_top25","vllm_v7_top25")]
C=["original","shuffle","paraphrase","noto","noto_distractor","counterfactual"]
acc={}
for n,p in M:
    for c in C:
        f=f"eval_out/vllm/{p}__{c}.jsonl"
        if os.path.isfile(f):
            R=[json.loads(l) for l in open(f) if l.strip()]
            if R: acc[(n,c)]=sum(r['ok'] for r in R)/len(R)
print(f"{'condicion':18s}"+"".join(f"{n:>15s}" for n,_ in M))
print("-"*78)
for c in C:
    print(f"{c:18s}"+"".join(
        f"{acc[(n,c)]:15.4f}" if (n,c) in acc else f"{'-':>15s}" for n,_ in M))
print("-"*78)
fila=""
for n,_ in M:
    if (n,'noto') in acc and (n,'noto_distractor') in acc:
        fila+=f"{acc[(n,'noto_distractor')]-acc[(n,'noto')]:+15.4f}"
    else: fila+=f"{'-':>15s}"
print(f"{'PENALIZACION NOTA':18s}"+fila)
print("\n  (la penalizacion por NOTA es lo que v7 intenta arreglar con los 985")
print("   items de 'ninguna de las anteriores', 604 positivos y 381 negativos)")
PY
echo
echo "==== eval de v7 terminada · $(date) ===="
