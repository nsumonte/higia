#!/usr/bin/env python3
"""
construir_corpus_v5.py — ensambla el corpus v5 = v4 + MCQ con CoT del base.
===========================================================================
Mezcla el corpus abierto existente con los ítems de alternativas cuyo
razonamiento generó el propio modelo base (tools/generar_cot_mcq.py).

POR QUÉ
-------
v4 entrena "escribe prosa clínica" y el eval mide "descarta cuatro alternativas
y elige una": 3.3% de las preguntas tienen líneas `a) ...` y 0 de 118 451
respuestas son una letra. Los MCQ cierran ese hueco. Y como el CoT lo escribió
el propio base, los mismos ítems hacen de replay on-distribution.

DOS DECISIONES QUE PARECEN DETALLES Y NO LO SON
----------------------------------------------
1. `taxonomia_bloom` se deja AUSENTE en los MCQ. Medido: los 118 451 registros
   de v4 tampoco la tienen, así que el currículum de Bloom del trainer está
   inerte y todo cae en `unknown_bucket`, que se baraja. Si se etiquetaran solo
   los MCQ, `curriculum_order()` los pondría en un bucket real y por tanto
   TODOS al principio de cada época, agrupados. Sin etiqueta se mezclan.

2. La proporción se calcula sobre el corpus FINAL, no sobre v4. `--pct_mcq 5`
   significa que los MCQ son el 5% de lo que el modelo ve, que es lo que
   importa.

MUESTREO ESTRATIFICADO
----------------------
Los MCQ aceptados no se toman por orden de fichero: HEAD-QA viene ordenado por
categoría y cuaderno, así que un prefijo sería casi todo farmacología. Se
reparte proporcionalmente entre fuentes y categorías, priorizando casimedicos
(trae viñeta clínica y explicación de médico, el formato más cercano a EUNACOM).

Uso:
  python3 tools/construir_corpus_v5.py --cot gen/cot_mcq.jsonl --pct_mcq 5
  python3 tools/construir_corpus_v5.py --cot gen/cot_mcq.jsonl --pct_mcq 5 --dry_run
"""
import argparse
import collections
import json
import os
import random

CLAVES_CONTRATO = ("Pregunta", "Respuesta", "Razonamiento_Complejo",
                   "taxonomia_bloom", "Archivo_fuente")


def pcts(xs, etiqueta):
    xs = sorted(xs)
    if not xs:
        print(f"  {etiqueta:34s} (vacio)")
        return
    q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
    print(f"  {etiqueta:34s} n={len(xs):6d}  media={sum(xs)/len(xs):7.1f}  "
          f"p10={q(.1):5d}  p50={q(.5):5d}  p90={q(.9):5d}  max={xs[-1]:5d}  "
          f"IQR/med={((q(.75)-q(.25))/max(1,q(.5))):.2f}")


def estratificado(items, n, semilla=42):
    """Reparte n plazas proporcionalmente entre (fuente, categoria)."""
    rng = random.Random(semilla)
    grupos = collections.defaultdict(list)
    for it in items:
        m = it.get("meta") or {}
        clave = (it["fuente"], str(m.get("categoria") or m.get("tipo") or "-"))
        grupos[clave].append(it)
    for g in grupos.values():
        rng.shuffle(g)
    # casimedicos primero: viñeta clínica + explicación de médico
    orden = sorted(grupos, key=lambda k: (k[0] != "casimedicos", k))
    sel, i = [], 0
    while len(sel) < n and any(grupos[k] for k in orden):
        k = orden[i % len(orden)]
        if grupos[k]:
            sel.append(grupos[k].pop())
        i += 1
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4", default="/home/nvidia/higia/shared/data/corpus_v4_limpio.json")
    ap.add_argument("--cot", required=True, help="jsonl de generar_cot_mcq.py")
    ap.add_argument("--pct_mcq", type=float, default=5.0,
                    help="porcentaje de MCQ sobre el corpus FINAL")
    ap.add_argument("--salida", default="/home/nvidia/higia/shared/data/corpus_v5.json")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    v4 = json.load(open(args.v4))
    cot = [json.loads(l) for l in open(args.cot) if l.strip()]
    print(f">>> v4  : {len(v4)} registros")
    print(f">>> MCQ : {len(cot)} con CoT aceptado")

    # dedup por id, por si se concatenaron shards con solape
    vistos, cot_u = set(), []
    for c in cot:
        if c["id"] in vistos:
            continue
        vistos.add(c["id"])
        cot_u.append(c)
    if len(cot_u) != len(cot):
        print(f"    ({len(cot)-len(cot_u)} duplicados por id descartados)")
    cot = cot_u

    # n tal que n / (len(v4) + n) = pct/100
    p = args.pct_mcq / 100.0
    n_obj = int(round(len(v4) * p / (1 - p))) if p < 1 else len(cot)
    n = min(n_obj, len(cot))
    if n < n_obj:
        print(f"    ⚠ se piden {n_obj} para el {args.pct_mcq}% y solo hay {len(cot)}. "
              f"Quedan en {100*n/(len(v4)+n):.2f}%")
    sel = estratificado(cot, n, args.semilla)
    print(f">>> seleccionados {len(sel)} MCQ "
          f"({100*len(sel)/(len(v4)+len(sel)):.2f}% del corpus final)")
    rep = collections.Counter(
        (c["fuente"], str((c.get("meta") or {}).get("categoria")
                          or (c.get("meta") or {}).get("tipo") or "-"))
        for c in sel)
    for k, v in rep.most_common(10):
        print(f"    {k[0]:12s} {k[1][:28]:28s} {v:5d}")

    nuevos = []
    for c in sel:
        r = {"Pregunta": c["Pregunta"], "Respuesta": c["Respuesta"],
             "Razonamiento_Complejo": c["Razonamiento_Complejo"],
             "Archivo_fuente": c["Archivo_fuente"]}
        # taxonomia_bloom AUSENTE a proposito: ver el docstring
        nuevos.append(r)

    # verificaciones contra el contrato del trainer
    malos = [r for r in nuevos if not r.get("Pregunta") or not r.get("Respuesta")]
    if malos:
        raise SystemExit(f"✗ {len(malos)} MCQ sin Pregunta o Respuesta; el trainer "
                         "los tiraria en silencio")
    con_bloom = sum(1 for r in v4 if str(r.get("taxonomia_bloom", "")).strip())
    print(f"\n>>> v4 con taxonomia_bloom: {con_bloom}/{len(v4)}")
    if con_bloom == 0:
        print("    el curriculum de Bloom esta INERTE en v4 (todo a unknown_bucket).")
        print("    por eso los MCQ tampoco la llevan: etiquetarlos solo a ellos los")
        print("    pondria a todos al principio de cada epoca.")
    elif con_bloom > 0:
        print("    ⚠ v4 SI trae etiquetas. Revisa si los MCQ deberian llevarla,")
        print("      o quedaran agrupados al final en unknown_bucket.")

    print("\n>>> longitud del razonamiento (palabras)")
    pcts([len(str(r.get("Razonamiento_Complejo", "")).split())
          for r in v4 if r.get("Razonamiento_Complejo")], "v4 CoT")
    pcts([len(r["Razonamiento_Complejo"].split()) for r in nuevos], "MCQ CoT (generado por el base)")
    pcts([len(str(r.get("Respuesta", "")).split()) for r in v4], "v4 Respuesta")
    pcts([len(r["Respuesta"].split()) for r in nuevos], "MCQ Respuesta")

    n_letra = sum(1 for r in nuevos
                  if "respuesta:" in r["Respuesta"].lower()[-80:])
    print(f"\n>>> MCQ cuya Respuesta declara la letra al final: {n_letra}/{len(nuevos)}")
    print("    (el harness elicita con '\\n\\nRespuesta: (' — en v4 son 0 de 118 451)")

    if args.dry_run:
        print("\n(DRY-RUN: nada escrito)")
        return

    final = v4 + nuevos
    random.Random(args.semilla).shuffle(final)
    os.makedirs(os.path.dirname(args.salida) or ".", exist_ok=True)
    with open(args.salida, "w") as fh:
        json.dump(final, fh, ensure_ascii=False)
    mb = os.path.getsize(args.salida) / 1e6
    print(f"\n✓ {len(final)} registros -> {args.salida}  ({mb:.0f} MB)")
    print(f"  entrenar con:  DATA_PATH={args.salida} RESPONSE_FORMAT=native ...")


if __name__ == "__main__":
    main()
