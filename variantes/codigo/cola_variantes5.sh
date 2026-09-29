#!/usr/bin/env bash
# ============================================================
#  cola_variantes5.sh — la matriz de 6 condiciones sobre los 5 modelos.
#
#  Condiciones (§6): original shuffle paraphrase noto noto_distractor
#  counterfactual. Ya estaban medidas para base, v5_full, v5_top25 y v7_top25;
#  faltan control, d03 y v9, que son justo los que salieron de la Parte 4-5.
#
#  Se REPITEN los 5 aunque base y v7 ya tuvieran numero: aquellos se corrieron
#  con otra version del arnes, y una matriz donde dos celdas vienen de otra
#  corrida invita a comparaciones que no se sostienen. Cuesta 15 min por modelo.
#
#  Las 6 condiciones van en UNA invocacion por shard: el modelo se carga una
#  sola vez y las recorre. Cargarlo 6 veces son 12 min por GPU tirados.
#
#  Interesa sobre todo `noto` (ninguna de las anteriores): es donde el SFT hace
#  mas dano — base 0.6013 contra 0.5663 de v7 — y donde peor calibrado esta
#  todo el mundo (ECE 0.31 del base, 0.42 de v7).
# ============================================================
set -u
cd /home/nvidia/eunacom_variantes
source tools/entorno.sh
PY="$VENV/bin/python"
NGPU=7
CONDS="original shuffle paraphrase noto noto_distractor counterfactual"
OUT=eval_out/vllm

while [ -f logs/ner_tb.log ] && ! grep -q "FIN_NERTB" logs/ner_tb.log; do sleep 30; done
echo "== *TEMIST terminado, arranca la matriz de condiciones =="
nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9 2>/dev/null
sleep 10

declare -a NOM=(m5_base m5_control m5_d03 m5_v9 m5_v7)
declare -a REPO=("Qwen/Qwen3.5-9B" /data/higia_train/vllm/control \
                 /data/higia_train/vllm/d03 /data/higia_train/vllm/v9_top25 \
                 /data/higia_train/vllm/v7_top25_ep2)

T0=$(date +%s)
for k in "${!NOM[@]}"; do
  n="${NOM[$k]}"; t0=$(date +%s); pids=()
  echo "==== $n · $(date +%H:%M:%S) ===="
  for g in $(seq 0 $((NGPU-1))); do
    QS=""; OS=""
    for c in $CONDS; do
      QS="$QS prompts/preguntas_${c}_formatted.json"
      OS="$OS $OUT/${n}__${c}.s${g}.jsonl"
    done
    CUDA_VISIBLE_DEVICES=$g "$PY" tools/eval_vllm.py --repo "${REPO[$k]}" \
      --questions $QS --out $OS --shard "${g}/${NGPU}" --max_new 4096 \
      --response_format native > "$OUT/${n}_shard${g}.log" 2>&1 &
    pids+=($!)
  done
  malos=0
  for p in "${pids[@]}"; do wait "$p" || malos=$((malos+1)); done
  for c in $CONDS; do
    cat "$OUT/${n}__${c}".s*.jsonl > "$OUT/${n}__${c}.jsonl" 2>/dev/null
  done
  echo "  $n: $((($(date +%s)-t0)/60)) min · $malos fallidos"
done
echo "==== total $((($(date +%s)-T0)/60)) min ===="

"$PY" - <<'PY'
import json, glob, os, collections
CONDS = "original shuffle paraphrase noto noto_distractor counterfactual".split()
MOD = ["m5_base", "m5_control", "m5_d03", "m5_v7", "m5_v9"]
acc, ece = {}, {}
import math
for m in MOD:
    for c in CONDS:
        f = f"eval_out/vllm/{m}__{c}.jsonl"
        if not os.path.exists(f): continue
        rs = [json.loads(l) for l in open(f) if l.strip()]
        if not rs: continue
        acc[(m, c)] = sum(bool(r["ok"]) for r in rs) / len(rs)
        # ECE en 15 bins sobre la confianza de la letra elegida
        B = [[0, 0.0, 0.0] for _ in range(15)]
        for r in rs:
            sc = r.get("scores") or {}
            if not sc: continue
            t = sum(sc.values()) or 1.0
            p = {k: v / t for k, v in sc.items()}
            pr = max(p, key=p.get); cf = p[pr]
            b = min(int(cf * 15), 14)
            B[b][0] += 1; B[b][1] += cf; B[b][2] += 1.0 if pr == r["correct"] else 0.0
        n = sum(x[0] for x in B) or 1
        ece[(m, c)] = sum(nb * abs(s / nb - a / nb) for nb, s, a in B if nb) / n
for titulo, d in (("ACCURACY", acc), ("ECE", ece)):
    print(f"\n=== {titulo} ===")
    print(f"  {'modelo':12s}" + "".join(f"{c[:13]:>15s}" for c in CONDS))
    for m in MOD:
        if not any((m, c) in d for c in CONDS): continue
        print(f"  {m.replace('m5_',''):12s}" +
              "".join(f"{d.get((m,c),float('nan')):>15.4f}" for c in CONDS))
PY
echo "FIN_VARIANTES5"
