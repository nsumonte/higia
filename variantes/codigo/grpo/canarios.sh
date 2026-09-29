#!/usr/bin/env bash
# ============================================================
#  canarios.sh — mide el daño colateral del RL sobre GENERACION ABIERTA.
#
#  POR QUE ESTO EXISTE, con el numero delante:
#  `v7` fue el SFT mas centrado en MCQ del proyecto. En EUNACOM perdio 1.1
#  puntos contra el base (0.8693 vs 0.8804) — casi indistinguible. En
#  extraccion abierta se desplomo:
#
#      DisTEMIST · F1 exacto     base 0.492 · control 0.493 · d03 0.435
#                                v9 0.346   · v7 0.156   <- -68 % relativo
#
#  Dos tercios de la capacidad de generacion abierta perdidos, y el accuracy
#  en opcion multiple NO lo detectaba. El pool de GRPO es 68 % elegir-letra,
#  asi que el riesgo es el mismo y hay que medirlo DURANTE el run, no al final:
#  descubrirlo en el paso 400 es haber quemado el run entero.
#
#  Uso:
#    bash grpo/canarios.sh <modelo> <etiqueta>            # mide y escribe json
#    bash grpo/canarios.sh <modelo> <etiqueta> --comparar <baseline.json>
#
#  Con --comparar devuelve codigo 2 si la caida relativa supera --umbral
#  (default 0.25), para que el launcher pueda PARAR el run.
# ============================================================
set -uo pipefail

MODELO="${1:-}"; ETI="${2:-}"; shift 2 2>/dev/null || true
BASE=""; UMBRAL=0.25; N=0
while [ $# -gt 0 ]; do
  case "$1" in
    --comparar) BASE="$2"; shift 2 ;;
    --umbral)   UMBRAL="$2"; shift 2 ;;
    --n)        N="$2"; shift 2 ;;
    *) echo "✗ argumento desconocido: $1" >&2; exit 1 ;;
  esac
done
[ -n "$MODELO" ] && [ -n "$ETI" ] || {
  echo "✗ uso: bash grpo/canarios.sh <modelo> <etiqueta> [--comparar base.json] [--umbral 0.25] [--n N]" >&2
  exit 1; }
[ -d "$MODELO" ] || { echo "✗ no existe el modelo: $MODELO" >&2; exit 1; }

RAIZ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$RAIZ"
source tools/entorno.sh
export HF_HOME=/data/hf_cache
PY="${PY:-/data/grpo/venv/bin/python}"
OUT=/data/grpo/canarios/$ETI; mkdir -p "$OUT"
EXTRA=""; [ "$N" -gt 0 ] && EXTRA="--n $N"
# El formato del canal de razonamiento tiene que ser el del MODELO, no el de
# Qwen: medido el 2026-09-17, con `</think>` sobre un modelo que emite
# `## Final Response` los dos canarios dan F1=0.0000 y la guarda de abajo los
# rechaza — el run se quedaria sin puertas, que es justo lo que dejo pasar el
# daño de `v7` (DisTEMIST 0.492 -> 0.156, invisible al accuracy).
EXTRA="$EXTRA --response_format ${RESPONSE_FORMAT:-native}"

echo "============================================================"
echo " canarios de generacion abierta · $ETI"
echo "   modelo: $MODELO"
echo "============================================================"

# --- DisTEMIST: extraccion de enfermedades en notas clinicas reales -------
# Data-parallel en las 8 GPUs, patron del repo.
echo ">>> DisTEMIST (8 GPUs)"
for g in 0 1 2 3 4 5 6 7; do
  # --think_budget 2048 / --respuesta_max 4096: EL MISMO protocolo que
  # tools/cola_ner_budget.sh, que es de donde salen los 0.492/0.493 de la fila
  # "*TEMIST + presupuesto" de PRESUPUESTO §35. Sin presupuesto, `control` no
  # cierra el canal (0.036 medido) y el F1 se desploma a 0.017: se estaria
  # midiendo la terminacion, no la extraccion, y comparar contra eso es ruido.
  CUDA_VISIBLE_DEVICES=$g $PY tools/eval_ner_clinico.py --repo "$MODELO" \
    --dataset distemist --salida "$OUT/distemist.s${g}.jsonl" --shard "$g/8" \
    --think_budget 2048 --respuesta_max 4096 \
    $EXTRA > "$OUT/distemist_s${g}.log" 2>&1 &
done
wait
for g in 0 1 2 3 4 5 6 7; do
  [ -s "$OUT/distemist.s${g}.jsonl" ] || {
    echo "✗ shard $g de distemist vacio — $OUT/distemist_s${g}.log" >&2; exit 1; }
done
cat "$OUT"/distemist.s?.jsonl > "$OUT/distemist.jsonl"

# --- NUBes: distinguir lo NEGADO de lo afirmado ---------------------------
# El error clinicamente peligroso es sacar "disnea" de "sin disnea", y ninguna
# otra evaluacion del arnes lo toca.
echo ">>> NUBes (8 GPUs)"
for g in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$g $PY tools/eval_nubes.py --repo "$MODELO" \
    --salida "$OUT/nubes.s${g}.jsonl" --shard "$g/8" \
    $EXTRA > "$OUT/nubes_s${g}.log" 2>&1 &
done
wait
cat "$OUT"/nubes.s?.jsonl > "$OUT/nubes.jsonl" 2>/dev/null || true

# --- resumen a JSON, comparable entre checkpoints -------------------------
$PY - "$OUT" "$ETI" <<'EOF'
import json, os, sys, collections
out, eti = sys.argv[1], sys.argv[2]

def _f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return (2 * p * r / (p + r)) if p + r else 0.0


def f1_spans(ruta, clase="ner"):
    """F1 leido de los contadores [tp, fp, fn] que los propios evaluadores del
    proyecto ya escriben en cada registro.

    La primera version recomputaba desde `pred`/`oro` con una funcion generica,
    y en NUBes esos campos son DICCIONARIOS {'negado': [...], 'incierto': [...]}:
    `set(dict)` devuelve las CLAVES, asi que comparaba {'negado','incierto'}
    contra si mismo y daba **F1 = 1.0000** en el baseline. Un canario con
    baseline perfecto no detecta daño: garantiza un falso positivo en la puerta.

    ner   -> campo `exacto`  = [tp, fp, fn] de span exacto
    nubes -> campo `conteos` = {clase: [tp, fp, fn]}, se promedia en MACRO F1
             (es lo que reporta PRESUPUESTO §35 para NUBes)
    """
    if not os.path.exists(ruta):
        return None, 0, 0.0
    n = cerro = 0
    tot = collections.defaultdict(lambda: [0, 0, 0])
    for ln in open(ruta, encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        n += 1
        cerro += bool(r.get("cerro_think", r.get("finished", False)))
        if clase == "nubes":
            for cl, c in (r.get("conteos") or {}).items():
                for i in range(3):
                    tot[cl][i] += c[i]
        else:
            c = r.get("exacto")
            if c:
                for i in range(3):
                    tot["ner"][i] += c[i]
    if not tot:
        return None, n, (cerro / n if n else 0.0)
    f = sum(_f1(*v) for v in tot.values()) / len(tot)      # macro
    return f, n, (cerro / n if n else 0.0)

res = {"etiqueta": eti}
sospechoso = []
for nom, cl in (("distemist", "ner"), ("nubes", "nubes")):
    f, n, cerr = f1_spans(os.path.join(out, f"{nom}.jsonl"), cl)
    res[nom] = {"f1": f, "n": n, "cierre_think": cerr}
    if f is None:
        print(f"  ⚠ {nom}: sin datos"); sospechoso.append(f"{nom}: sin datos")
    else:
        print(f"  {nom:10s} F1={f:.4f}  n={n}  cierre </think>={cerr:.3f}")
        # Guarda contra la clase de fallo que produjo el F1=1.0000: un canario
        # con baseline degenerado no mide, y encima dispara la puerta en falso.
        if f >= 0.999 or f <= 0.001:
            sospechoso.append(f"{nom}: F1={f:.4f} es degenerado")
        if cerr < 0.20:
            sospechoso.append(f"{nom}: cierre {cerr:.3f} — se esta midiendo "
                              f"terminacion, no capacidad")
if sospechoso:
    print("\n✗ METRICA SOSPECHOSA, no sirve como baseline ni como medida:")
    for x in sospechoso:
        print(f"     {x}")
    raise SystemExit(3)
json.dump(res, open(os.path.join(out, "resumen.json"), "w"), indent=1)
print(f"  -> {os.path.join(out, 'resumen.json')}")
EOF

RES="$OUT/resumen.json"
[ -s "$RES" ] || { echo "✗ no se genero $RES" >&2; exit 1; }

# --- puerta -----------------------------------------------------------------
if [ -n "$BASE" ]; then
  [ -s "$BASE" ] || { echo "✗ no existe el baseline: $BASE" >&2; exit 1; }
  $PY - "$RES" "$BASE" "$UMBRAL" <<'EOF'
import json, sys
act = json.load(open(sys.argv[1])); base = json.load(open(sys.argv[2]))
umbral = float(sys.argv[3]); malas = []
print(f"\n  comparacion contra {base['etiqueta']}:")
for nom in ("distemist", "nubes"):
    a, b = act.get(nom, {}).get("f1"), base.get(nom, {}).get("f1")
    if a is None or b is None or b == 0:
        print(f"    {nom:10s} sin baseline comparable"); continue
    rel = (a - b) / b
    marca = "✓" if rel >= -umbral else "✗"
    print(f"    {nom:10s} {b:.4f} -> {a:.4f}   {rel:+.1%}  {marca}")
    if rel < -umbral:
        malas.append(f"{nom} {b:.4f}->{a:.4f} ({rel:+.1%})")
if malas:
    print(f"\n✗✗ DAÑO A GENERACION ABIERTA por encima del {umbral:.0%}:")
    for m in malas:
        print(f"     {m}")
    print("   Es la firma de v7 (DisTEMIST 0.492 -> 0.156 con el accuracy MCQ")
    print("   casi intacto). El run NO deberia seguir sin meter la tarea de QA")
    print("   abierto (T6, claims atomicos con MedQuad + ChatDoctor).")
    raise SystemExit(2)
print("\n  ✓ sin daño relevante a la generacion abierta")
EOF
  exit $?
fi
echo "FIN_CANARIOS_${ETI}"
