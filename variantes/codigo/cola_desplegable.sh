#!/usr/bin/env bash
# ============================================================
#  cola_desplegable.sh — el modelo desplegable: v9 + WiSE-FT.
#
#  POR QUE NO UN FULL SFT
#  Los objetivos de despliegue ya estan saturados con el parcial:
#      base 100% ingles, 78% completas, 231 imparseables, think 1748
#      v9     0% ingles, 94.5% completas, 66 imparseables, think 809
#  Un full costaria ~2 puntos mas de exactitud (medido: -3.2 en v4, -2.1 en v5)
#  para mejorar marginalmente metricas ya saturadas.
#
#  POR QUE WiSE-FT NO DESHACE EL TRABAJO
#  Medido sobre v7: con alpha=0.7 (70% base) el modelo SIGUE al 0% de ingles y
#  con 92% de respuestas completas, mientras la exactitud vuelve al nivel del
#  base. Idioma y formato son comportamientos de baja dimension y sobreviven a
#  la interpolacion; la exactitud depende de conocimiento fino que el base
#  restaura.
#
#  Se prueban 3 alphas y se evaluan con 5 semillas + PeruMedQA-2022 + las
#  metricas de despliegue, para elegir con datos y no con una sola medicion.
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
PY=/home/nvidia/eunacom_eval/.venv/bin/python
export PATH=/home/nvidia/eunacom_eval/.venv/bin:$PATH
export HF_HOME=/data/hf_cache HF_TOKEN=${TOKEN_POR_ENTORNO}
OUT=eval_out/vllm
BASE=$(ls -d /data/hf_cache/hub/models--Qwen--Qwen3.5-9B/snapshots/*/ | head -1)
V9=/data/higia_train/ckpts/higia_qwen3.5_9b_v9_top25_2ep_native/checkpoint-1-9532/tfmr
[ -d "$V9" ] || { echo "✗ no existe $V9"; exit 1; }

echo "== 1/3 merges =="
source ~/higia-uq/.venv/bin/activate
for A in 0.3 0.4 0.5; do
  B=$(python3 -c "print(round(1-$A,2))"); N="d${A/./}"
  echo "  alpha=$A ($A base + $B v9)"
  python3 tools/merge_ckpts.py --metodo promedio --modelos "$BASE:$A" "$V9:$B" \
      --donante "$V9" --salida "/data/higia_train/merges/$N" --force 2>&1 | tail -2 || exit 1
  python3 tools/ckpt_para_vllm.py --ckpt "/data/higia_train/merges/$N" \
      --salida "/data/higia_train/vllm/$N" --force 2>&1 | tail -1 || exit 1
done
deactivate 2>/dev/null || true

echo
echo "== 2/3 evaluando (5 semillas + peru22) =="
QS=""; for s in 1 2 3 4 5; do QS="$QS prompts/euS${s}_original_formatted.json"; done
QS="$QS prompts/peru22_original_formatted.json"
for N in d03 d04 d05; do
  echo "  --- $N ---"
  OS=""; for f in $QS; do s=$(basename "$f" | sed 's/_original_formatted.json//'); OS="$OS $OUT/${N}__${s}.SHARD.jsonl"; done
  pids=()
  for g in $(seq 0 6); do
    OSG="${OS//.SHARD./.s${g}.}"
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_vllm.py --repo "/data/higia_train/vllm/$N" \
      --questions $QS --out $OSG --shard "${g}/7" --max_new 4096 \
      --response_format native > "$OUT/${N}_shard${g}.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || true; done
  for f in $QS; do s=$(basename "$f" | sed 's/_original_formatted.json//'); cat "$OUT/${N}__${s}".s*.jsonl > "$OUT/${N}__${s}.jsonl" 2>/dev/null; done
done

echo
echo "== 3/3 TABLA DE DESPLIEGUE =="
source ~/higia-uq/.venv/bin/activate
python3 - <<'PY'
import json, os, re, math, statistics as st
EN = re.compile(r'\b(the|patient|answer|therefore|because)\b', re.I)
def leer(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.isfile(p) else []
mods = [("base","eu_base"),("v9","v9"),("d03","d03"),("d04","d04"),("d05","d05")]
print(f"{'modelo':8s}{'EUNACOM':>18s}{'peru22':>9s}{'fin':>7s}{'acuer':>7s}{'imparse':>9s}{'ingles':>8s}{'think':>7s}")
for nom, pref in mods:
    A = []
    for s in range(1, 6):
        R = leer(f"eval_out/vllm/{pref}__euS{s}.jsonl")
        if R: A.append(sum(r['ok'] for r in R)/len(R))
    R1 = leer(f"eval_out/vllm/{pref}__euS1.jsonl")
    P = leer(f"eval_out/vllm/{pref}__peru22.jsonl")
    if not R1: continue
    ag = [r for r in R1 if r['pred_text'] is not None]
    T = sorted(r['think_tokens'] for r in R1)
    eu = (f"{st.mean(A):.4f}±{st.stdev(A):.4f}" if len(A) > 1 else f"{A[0]:.4f}     " if A else "-")
    pe = f"{sum(r['ok'] for r in P)/len(P):.4f}" if P else "-"
    print(f"{nom:8s}{eu:>18s}{pe:>9s}{sum(r['finished'] for r in R1)/len(R1):7.3f}"
          f"{sum(1 for r in ag if r['pred_text']==r['pred_elicit'])/len(ag):7.3f}"
          f"{len(R1)-len(ag):9d}{sum(1 for r in R1 if EN.search(r['response'][:300]))/len(R1):8.1%}"
          f"{T[len(T)//2]:7d}")
print("\n  EUNACOM = media ± sd de 5 semillas · el resto medido en la semilla 1")
print("  fin = fraccion que emite EOS · acuer = acuerdo entre razonamiento y letra elicitada")
def mc(b,c):
    n=b+c
    if n==0: return 1.0
    k=min(b,c); return min(1.0,2*sum(math.comb(n,i) for i in range(k+1))/2**n)
B = {r['qid']: r for r in leer("eval_out/vllm/eu_base__euS1.jsonl")}
print("\n  pareado contra el base (semilla 1):")
for nom in ("v9","d03","d04","d05"):
    R = {r['qid']: r for r in leer(f"eval_out/vllm/{nom}__euS1.jsonl")}
    q = sorted(set(B) & set(R))
    if not q: continue
    b = sum(1 for k in q if B[k]['ok'] and not R[k]['ok'])
    c = sum(1 for k in q if R[k]['ok'] and not B[k]['ok'])
    print(f"    {nom:5s} solo base={b:3d}  solo {nom}={c:3d}  McNemar p={mc(b,c):.4f}")
PY
echo
echo "==== MODELO DESPLEGABLE LISTO · $(date) ===="
