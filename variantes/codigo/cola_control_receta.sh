#!/usr/bin/env bash
# ============================================================
#  cola_control_receta.sh — ¿degrada la RECETA o degradan los DATOS?
#
#  v9 destilo un profesor medido 2.5 puntos POR ENCIMA del base (27B 0.9015 vs
#  9B 0.8763, p=0.004), con rejection sampling y material in-domain, y aun asi
#  bajo a 0.8631 (0/5 semillas, t=-5.85) y perdio 3 puntos en PeruMedQA-2022
#  (p=0.006). Un objetivo demostrablemente mejor no ayudo.
#
#  Solo queda una explicacion por descartar: que el propio procedimiento degrade.
#  El control entrena con las RESPUESTAS DEL PROPIO BASE sobre los MISMOS
#  prompts y con la MISMA receta. Si el trainer es correcto, entrenar un modelo
#  sobre su propia politica es casi un no-op y deberia quedarse en 0.8804 +- sd.
#  Si baja, el problema es el procedimiento y ningun dato lo arregla.
#
#  La unica diferencia con v9 es QUIEN ESCRIBIO EL TARGET.
#
#  Esperas por MARCADOR DE LOG, nunca por pgrep (se auto-empareja con el shell
#  que crea el script y ya provoco un bloqueo permanente).
#
#  Uso: nohup bash tools/cola_control_receta.sh > logs/cola_control.log 2>&1 &
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
PY=/home/nvidia/eunacom_eval/.venv/bin/python
export PATH=/home/nvidia/eunacom_eval/.venv/bin:$PATH
export HF_HOME=/data/hf_cache
export HF_TOKEN=${TOKEN_POR_ENTORNO}
export WANDB_API_KEY=${WANDB_KEY_POR_ENTORNO}
OUT=eval_out/vllm
EXP=higia_qwen3.5_9b_control_onpolicy
TLOG=/home/nvidia/higia/shared/train_logs/control_onpolicy.log
CORPUS=/home/nvidia/higia/shared/data/corpus_control.json

# ---------- 1. generar el replay on-policy ----------
echo "== 1/5 generando replay on-policy (7 GPUs) · $(date) =="
rm -f gen/control_s*.jsonl
pids=()
for g in $(seq 0 6); do
  CUDA_VISIBLE_DEVICES=$g "$PY" tools/gen_replay_onpolicy.py \
    --fuente data/prompts_control.json --n 60000 --shard "${g}/7" \
    --max_tokens 6144 --salida "gen/control_s${g}.jsonl" \
    > "gen/control_s${g}.log" 2>&1 &
  pids+=($!)
done
malos=0; for p in "${pids[@]}"; do wait "$p" || malos=$((malos+1)); done
[ "$malos" -eq 0 ] || echo "  ⚠ $malos de 7 shards fallaron"
cat gen/control_s*.jsonl > gen/control_onpolicy.jsonl
echo "  $(wc -l < gen/control_onpolicy.jsonl) de 60000 aceptados"

# ---------- 2. corpus del control ----------
echo
echo "== 2/5 corpus =="
source ~/higia-uq/.venv/bin/activate
python3 - <<'PY'
import json, os
from transformers import AutoTokenizer
from jinja2 import Template
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")
tmpl = Template(tok.chat_template)
SYS = "Eres un asistente médico experto. Responde de forma precisa y razonada."
def L(r):
    cot = r.get("Razonamiento_Complejo") or ""
    a = (f"<think>\n{cot}\n</think>\n\n{r['Respuesta']}" if cot
         else f"<think>\n\n</think>\n\n{r['Respuesta']}")
    f = tmpl.render(messages=[{"role": "user", "content": r["Pregunta"]},
                              {"role": "assistant", "content": a}],
                    bos_token=tok.bos_token, eos_token=tok.eos_token,
                    system_message=SYS, add_generation_prompt=False)
    return len(tok(f, add_special_tokens=False).input_ids)
R = [json.loads(l) for l in open("gen/control_onpolicy.jsonl") if l.strip()]
# mismo limite de 4096 que v9: es parte de la receta que se esta controlando
ok = [r for r in R if L(r) <= 4096]
print(f"  {len(R)} generados · {len(ok)} caben en 4096 ({len(ok)/max(1,len(R)):.1%})")
import random
random.Random(42).shuffle(ok)
json.dump(ok, open("/home/nvidia/higia/shared/data/corpus_control.json", "w"),
          ensure_ascii=False)
print(f"  -> corpus_control.json  ({len(ok)} registros)")
PY
deactivate 2>/dev/null || true
[ -f "$CORPUS" ] || { echo "✗ no se creo el corpus"; exit 1; }

# ---------- 3. entrenar, MISMA receta que v9 ----------
echo
echo "== 3/5 entrenando · $(date) =="
cd /home/nvidia/higia/shared
env WANDB_MODE=online CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 N_GPU=7 \
  DATA_PATH="$CORPUS" EXPERIMENT_NAME="$EXP" \
  RESPONSE_FORMAT=native TRAIN_TOP_FRAC=0.25 LR=3e-5 EPOCHS=2 \
  MAX_SEQ_LEN=4096 BSZ_PER_GPU=4 GRAD_ACCUM=11 WEIGHT_DECAY=0.01 \
  SAVE_EVERY=2000 MAX_CKPTS=6 \
  bash train/run_qwen_top20.sh > "$TLOG" 2>&1
cd /home/nvidia/eunacom_variantes
grep -q "Entrenamiento completado" "$TLOG" || { echo "✗ entrenamiento fallido"; tail -8 "$TLOG"; exit 1; }
sleep 120

# ---------- 4. convertir y evaluar ----------
CK=$(ls -dt /data/higia_train/ckpts/$EXP/checkpoint-*/ 2>/dev/null | head -1)
[ -n "$CK" ] || { echo "✗ sin checkpoints"; exit 1; }
echo
echo "== 4/5 convirtiendo y evaluando · $CK =="
source ~/higia-uq/.venv/bin/activate
python3 tools/ckpt_para_vllm.py --ckpt "${CK}tfmr" --salida /data/higia_train/vllm/control --force 2>&1 | tail -2 || exit 1
deactivate 2>/dev/null || true

QS=""; for s in 1 2 3 4 5; do QS="$QS prompts/euS${s}_original_formatted.json"; done
QS="$QS prompts/peru22_original_formatted.json"
OS=""; for f in $QS; do s=$(basename "$f" | sed 's/_original_formatted.json//'); OS="$OS $OUT/control__${s}.SHARD.jsonl"; done
pids=()
for g in $(seq 0 6); do
  OSG="${OS//.SHARD./.s${g}.}"
  CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_vllm.py --repo /data/higia_train/vllm/control \
    --questions $QS --out $OSG --shard "${g}/7" --max_new 4096 \
    --response_format native > "$OUT/control_shard${g}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || true; done
for f in $QS; do
  s=$(basename "$f" | sed 's/_original_formatted.json//')
  cat "$OUT/control__${s}".s*.jsonl > "$OUT/control__${s}.jsonl" 2>/dev/null
done

# ---------- 5. veredicto ----------
echo
echo "== 5/5 VEREDICTO =="
source ~/higia-uq/.venv/bin/activate
python3 - <<'PY'
import json, os, math, statistics as st
def leer(p):
    return {json.loads(l)['qid']: json.loads(l) for l in open(p) if l.strip()} if os.path.isfile(p) else {}
def mc(b,c):
    n=b+c
    if n==0: return 1.0
    k=min(b,c); return min(1.0,2*sum(math.comb(n,i) for i in range(k+1))/2**n)
print("EUNACOM · 5 semillas")
print(f"{'semilla':9s}{'base':>9s}{'v9':>9s}{'control':>10s}")
A={'base':[], 'v9':[], 'control':[]}
for s in range(1,6):
    r={'base':leer(f"eval_out/vllm/eu_base__euS{s}.jsonl"),
       'v9':leer(f"eval_out/vllm/v9__euS{s}.jsonl"),
       'control':leer(f"eval_out/vllm/control__euS{s}.jsonl")}
    fila=f"  {s:<7d}"
    for k in ('base','v9','control'):
        if r[k]:
            a=sum(x['ok'] for x in r[k].values())/len(r[k]); A[k].append(a); fila+=f"{a:9.4f}" if k!='control' else f"{a:10.4f}"
        else: fila += f"{'-':>9s}" if k!='control' else f"{'-':>10s}"
    print(fila)
print("  "+"-"*36)
for et,fn in [("media",st.mean),("sd",lambda x: st.stdev(x) if len(x)>1 else 0)]:
    fila=f"  {et:<7s}"
    for k in ('base','v9','control'):
        fila += (f"{fn(A[k]):9.4f}" if k!='control' else f"{fn(A[k]):10.4f}") if A[k] else (f"{'-':>9s}" if k!='control' else f"{'-':>10s}")
    print(fila)
if A['control'] and A['base']:
    d=[x-y for x,y in zip(A['control'],A['base'])]
    sd=st.stdev(d) if len(d)>1 else 0
    t=st.mean(d)/(sd/math.sqrt(len(d))) if sd else float('inf')
    print(f"\n  control - base: delta medio {st.mean(d):+.4f}  t={t:.2f} (gl={len(d)-1})")
    print(f"  el control gana en {sum(1 for x in d if x>0)}/{len(d)} semillas")
    print()
    if abs(st.mean(d)) < 0.005:
        print("  => LA RECETA ESTA SANA. Entrenar sobre su propia politica no")
        print("     degrada, asi que la caida de v7/v9 es atribuible al DATO.")
    else:
        print("  => LA RECETA DEGRADA. El modelo baja incluso entrenando con sus")
        print("     PROPIAS respuestas: el problema es el procedimiento (plantilla,")
        print("     tokens especiales, LR, optimizador) y ningun corpus lo arregla.")
        print(f"     Referencia: v9 cayo {0.8631-0.8804:+.4f} con un profesor MEJOR que el base.")
print("\nPeruMedQA-2022")
for nom,f in [("base","eval_out/vllm/eu_base__peru22.jsonl"),
              ("v9","eval_out/vllm/v9__peru22.jsonl"),
              ("control","eval_out/vllm/control__peru22.jsonl")]:
    r=leer(f)
    if r: print(f"  {nom:8s} n={len(r):5d}  acc={sum(x['ok'] for x in r.values())/len(r):.4f}")
PY
echo
echo "==== CONTROL DE RECETA TERMINADO · $(date) ===="
