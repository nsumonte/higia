#!/usr/bin/env bash
# ============================================================
#  cola_v9_completa.sh — de corpus v9 a resultados, sin intervencion.
#
#    1. espera al ensamblado de v9
#    2. entrena top25 con la config de v7 (una sola variable: el corpus)
#    3. convierte el checkpoint para vLLM
#    4. evalua 5 semillas de EUNACOM + PeruMedQA-2022 (test in-domain nuevo)
#    5. imprime la tabla final contra base, v7 y el profesor 27B
#
#  Las esperas son por MARCADOR DE LOG, nunca por pgrep: `pgrep -f <patron>`
#  empareja tambien con el shell que creo este script, y eso ya provoco un
#  bloqueo permanente con las 8 GPUs libres.
#
#  Uso: nohup bash tools/cola_v9_completa.sh > logs/cola_v9.log 2>&1 &
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
PY=/home/nvidia/eunacom_eval/.venv/bin/python
export PATH=/home/nvidia/eunacom_eval/.venv/bin:$PATH
export HF_HOME=/data/hf_cache
export HF_TOKEN=${TOKEN_POR_ENTORNO}
export WANDB_API_KEY=${WANDB_KEY_POR_ENTORNO}

CORPUS=/home/nvidia/higia/shared/data/corpus_v9.json
EXP=higia_qwen3.5_9b_v9_top25_2ep_native
CKDIR=/data/higia_train/ckpts/$EXP
TLOG=/home/nvidia/higia/shared/train_logs/v9_top25_2ep.log
OUT=eval_out/vllm

# ---------- 1. esperar al ensamblado ----------
echo "== 1/5 comprobando el corpus v9 =="
until [ -f "$CORPUS" ] || grep -qE "Traceback|Error" logs/v9.log 2>/dev/null; do sleep 30; done
if ! grep -q "registros ->" logs/v9.log 2>/dev/null; then
  echo "✗ el ensamblado fallo"; tail -5 logs/v9.log; exit 1
fi
[ -f "$CORPUS" ] || { echo "✗ no existe $CORPUS"; exit 1; }
grep -v "^INFO" logs/v9.log | tail -14

# ---------- 2. entrenar ----------
echo
echo "== 2/5 entrenando · $(date) =="
cd /home/nvidia/higia/shared
# 7 GPUs, la 8a queda libre. CUDA_VISIBLE_DEVICES limita las visibles y N_GPU
# se lo dice a accelerate; sin las dos cosas, accelerate lanzaria 8 procesos.
# GRAD_ACCUM 10 -> 11 para compensar: 4 x 7 x 11 = 308, lo mas cerca posible del
# batch efectivo 320 de v7 (4 x 8 x 10). Queda un 3.75% por debajo.
env WANDB_MODE=online \
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 N_GPU=7 \
  DATA_PATH="$CORPUS" EXPERIMENT_NAME="$EXP" \
  RESPONSE_FORMAT=native TRAIN_TOP_FRAC=0.25 LR=3e-5 EPOCHS=2 \
  MAX_SEQ_LEN=4096 BSZ_PER_GPU=4 GRAD_ACCUM=11 WEIGHT_DECAY=0.01 \
  SAVE_EVERY=2000 MAX_CKPTS=10 \
  bash train/run_qwen_top20.sh > "$TLOG" 2>&1
cd /home/nvidia/eunacom_variantes
if ! grep -q "Entrenamiento completado" "$TLOG" 2>/dev/null; then
  echo "✗ el entrenamiento no termino bien"; tail -8 "$TLOG"; exit 1
fi
echo "== entrenamiento OK · $(date) =="
sleep 120

# ---------- 3. convertir ----------
CK=$(ls -dt "$CKDIR"/checkpoint-*/ 2>/dev/null | head -1)
[ -n "$CK" ] || { echo "✗ sin checkpoints"; exit 1; }
echo
echo "== 3/5 convirtiendo $CK =="
source ~/higia-uq/.venv/bin/activate
python3 tools/ckpt_para_vllm.py --ckpt "${CK}tfmr" \
    --salida /data/higia_train/vllm/v9_top25 --force 2>&1 | tail -2 || exit 1
deactivate 2>/dev/null || true

# ---------- 4. evaluar ----------
echo
echo "== 4/5 evaluando · $(date) =="
# prompts de PeruMedQA-2022 (test in-domain, split temporal, sin fuga)
source ~/higia-uq/.venv/bin/activate
python3 - <<'PY'
import json, os
from transformers import AutoTokenizer
from jinja2 import Template
if not os.path.isfile("prompts/peru22_original_formatted.json"):
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")
    tmpl = Template(tok.chat_template)
    Q = json.load(open("data/mcq_peru_test.json"))
    out = []
    for i, q in enumerate(Q):
        lin = [q["stem"].strip(), "", "Alternativas:"] + \
              [f"{l}) {q['options'][l]}" for l in "abcde" if l in q["options"]]
        p = tmpl.render(messages=[{"role": "user", "content": "\n".join(lin)}],
                        bos_token=tok.bos_token, eos_token=tok.eos_token,
                        add_generation_prompt=True)
        assert p.endswith("<think>\n")
        out.append({"question_id": f"PE_{i:05d}", "stem": q["stem"],
                    "options": q["options"], "correct_letter": q["correct"],
                    "prompt": p, "meta": q.get("meta", {})})
    json.dump(out, open("prompts/peru22_original_formatted.json", "w"),
              ensure_ascii=False)
    print(f"  peru22: {len(out)} prompts")
PY
deactivate 2>/dev/null || true

QS=""; for s in 1 2 3 4 5; do QS="$QS prompts/euS${s}_original_formatted.json"; done
QS="$QS prompts/peru22_original_formatted.json"

corre() {   # corre <nombre> <repo>
  local NOM="$1" REPO="$2"
  echo; echo "---- $NOM ----"
  local OS=""
  for f in $QS; do
    s=$(basename "$f" | sed 's/_original_formatted.json//')
    OS="$OS $OUT/${NOM}__${s}.SHARD.jsonl"
  done
  local pids=()
  for g in $(seq 0 6); do
    OSG="${OS//.SHARD./.s${g}.}"
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_vllm.py --repo "$REPO" \
      --questions $QS --out $OSG --shard "${g}/7" --max_new 4096 \
      --response_format native > "$OUT/${NOM}_v9_shard${g}.log" 2>&1 &
    pids+=($!)
  done
  local malos=0; for p in "${pids[@]}"; do wait "$p" || malos=$((malos+1)); done
  [ "$malos" -eq 0 ] || echo "  ⚠ $malos de 7 shards fallaron"
  for f in $QS; do
    s=$(basename "$f" | sed 's/_original_formatted.json//')
    cat "$OUT/${NOM}__${s}".s*.jsonl > "$OUT/${NOM}__${s}.jsonl" 2>/dev/null
    "$PY" -c "
import json;R=[json.loads(l) for l in open('$OUT/${NOM}__${s}.jsonl') if l.strip()]
print('  %-10s n=%5d acc=%.4f finished=%.3f'%('$s',len(R),sum(r['ok'] for r in R)/len(R),sum(r['finished'] for r in R)/len(R)))"
  done
}

corre v9 /data/higia_train/vllm/v9_top25
# el base sobre PeruMedQA-2022: es test nuevo, no hay referencia previa
echo; echo "---- base sobre peru22 (referencia) ----"
pids=()
for g in $(seq 0 6); do
  CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_vllm.py --repo Qwen/Qwen3.5-9B \
    --questions prompts/peru22_original_formatted.json \
    --out "$OUT/eu_base__peru22.s${g}.jsonl" --shard "${g}/7" --max_new 4096 \
    --response_format native > "$OUT/base_peru22_shard${g}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || true; done
cat "$OUT/eu_base__peru22".s*.jsonl > "$OUT/eu_base__peru22.jsonl" 2>/dev/null

# ---------- 5. tabla final ----------
echo
echo "== 5/5 resultados =="
source ~/higia-uq/.venv/bin/activate
python3 - <<'PY'
import json, os, math, statistics as st
def leer(p):
    return {json.loads(l)['qid']: json.loads(l) for l in open(p) if l.strip()} \
        if os.path.isfile(p) else {}
def mc(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)

print("EUNACOM · 5 semillas de barajado de alternativas")
print(f"{'semilla':9s}{'base':>9s}{'v7':>9s}{'v9':>9s}")
A = {'base': [], 'v7': [], 'v9': []}
for s in range(1, 6):
    f = {'base': f"eval_out/vllm/eu_base__euS{s}.jsonl",
         'v7':   f"eval_out/vllm/eu_v7__euS{s}.jsonl",
         'v9':   f"eval_out/vllm/v9__euS{s}.jsonl"}
    r = {k: leer(v) for k, v in f.items()}
    fila = f"  {s:<7d}"
    for k in ('base', 'v7', 'v9'):
        if r[k]:
            a = sum(x['ok'] for x in r[k].values()) / len(r[k])
            A[k].append(a); fila += f"{a:9.4f}"
        else:
            fila += f"{'-':>9s}"
    print(fila)
print("  " + "-" * 34)
fila = f"  {'media':<7s}"
for k in ('base', 'v7', 'v9'):
    fila += f"{st.mean(A[k]):9.4f}" if A[k] else f"{'-':>9s}"
print(fila)
fila = f"  {'sd':<7s}"
for k in ('base', 'v7', 'v9'):
    fila += f"{st.stdev(A[k]):9.4f}" if len(A[k]) > 1 else f"{'-':>9s}"
print(fila)

if A['v9'] and A['base']:
    d = [x - y for x, y in zip(A['v9'], A['base'])]
    t = st.mean(d) / (st.stdev(d) / math.sqrt(len(d))) if st.stdev(d) else float('inf')
    print(f"\n  v9 - base: delta medio {st.mean(d):+.4f}  t={t:.2f} (gl={len(d)-1})")
    print(f"  v9 gana en {sum(1 for x in d if x > 0)}/{len(d)} semillas")
    b = leer("eval_out/vllm/eu_base__euS1.jsonl"); v = leer("eval_out/vllm/v9__euS1.jsonl")
    q = sorted(set(b) & set(v))
    if q:
        bb = sum(1 for k in q if b[k]['ok'] and not v[k]['ok'])
        cc = sum(1 for k in q if v[k]['ok'] and not b[k]['ok'])
        print(f"  pareado semilla 1: solo base={bb} solo v9={cc} McNemar p={mc(bb,cc):.4f}")

print("\nPeruMedQA-2022 (test in-domain, split temporal, sin fuga)")
for nom, f in [("base", "eval_out/vllm/eu_base__peru22.jsonl"),
               ("v9",   "eval_out/vllm/v9__peru22.jsonl")]:
    r = leer(f)
    if r:
        print(f"  {nom:6s} n={len(r):5d}  acc={sum(x['ok'] for x in r.values())/len(r):.4f}")
b = leer("eval_out/vllm/eu_base__peru22.jsonl"); v = leer("eval_out/vllm/v9__peru22.jsonl")
q = sorted(set(b) & set(v))
if q:
    bb = sum(1 for k in q if b[k]['ok'] and not v[k]['ok'])
    cc = sum(1 for k in q if v[k]['ok'] and not b[k]['ok'])
    print(f"  pareado: solo base={bb} solo v9={cc} McNemar p={mc(bb,cc):.4f}")

print("\nreferencias ya medidas (EUNACOM semilla 1)")
print("  Qwen3.8-27B (profesor de v9)   0.9015")
print("  WiSE-FT alpha=0.3 sobre v7     0.8747")
PY
echo
echo "==== COLA v9 TERMINADA · $(date) ===="
