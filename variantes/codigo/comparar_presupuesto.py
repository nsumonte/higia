#!/usr/bin/env python3
"""
comparar_presupuesto.py — lee las corridas con y sin presupuesto de
razonamiento y decide si el largo del think explica la caída del SFT.
=====================================================================
Compara, sobre EXACTAMENTE los mismos qid:

  A (TECHO)  base sin presupuesto   vs  base con --think_budget
  B (PISO)   top25 sin presupuesto  vs  top25 con --think_min

Los baselines salen de las corridas de 1229 que ya existen, restringidas por
qid al subconjunto de la corrida con presupuesto. No hay que re-generarlos:
son los mismos modelos, formatos y max_new.

Tres cosas por par:

1. accuracy apareada + McNemar exacto sobre los discordantes. Con n=500 una
   diferencia de 2 puntos son ~10 preguntas; sin el test no se distingue de
   ruido.
2. el largo efectivo del razonamiento, para verificar que el techo/piso se
   aplicó de verdad y no solo se pidió.
3. el desglose por dificultad, con el mismo proxy del análisis original: el
   quintil de longitud del razonamiento del BASE sin presupuesto. Ahí es donde
   estaba la señal — el SFT perdía 2.5 puntos en lo fácil y 13 en lo difícil.

Uso:
  python3 tools/comparar_presupuesto.py \
      --base_full  eval_out/base/base_qwen35__original.jsonl \
      --base_techo eval_out/sub500/base_qwen35_tb600__original.jsonl \
      --top_full   eval_out/top25_3ep_native__original.jsonl \
      --top_piso   eval_out/sub500/top25_3ep_native_tm1200__original.jsonl
"""
import argparse
import json
import math
import os


def leer(path):
    if not path or not os.path.isfile(path):
        return None
    return {json.loads(l)["qid"]: json.loads(l) for l in open(path) if l.strip()}


def pal(r):
    return len(str(r.get("response", "")).split())


def acc_texto(rows):
    """La convención del harness: lo imparseable se EXCLUYE, no cuenta como error."""
    con = [r for r in rows if r.get("pred_text") is not None]
    if not con:
        return float("nan"), 0
    return sum(r["pred_text"] == r["correct"] for r in con) / len(con), len(con)


def mcnemar(b, c):
    """p exacto de dos colas sobre los discordantes (binomial 1/2)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    cola = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * cola)


def resumen(nombre, rows):
    n = len(rows)
    ae = sum(r["pred_elicit"] == r["correct"] for r in rows) / n
    at, nt = acc_texto(rows)
    fin = sum(1 for r in rows if r.get("finished")) / n
    L = sorted(pal(r) for r in rows)
    tt = sorted(r["think_tokens"] for r in rows if r.get("think_tokens") is not None)
    forz = sum(1 for r in rows if r.get("cierre_forzado")) / n
    print(f"  {nombre:26s} n={n:4d}  acc(elic)={ae:.4f}  acc(texto)={at:.4f} "
          f"(n={nt})  finished={fin:.3f}")
    print(f"  {'':26s} palabras  media={sum(L)/n:6.0f}  p50={L[n//2]:5d}  "
          f"p90={L[int(.9*n)]:5d}  max={L[-1]:5d}")
    if tt:
        print(f"  {'':26s} think_tok media={sum(tt)/len(tt):6.0f}  "
              f"p50={tt[len(tt)//2]:5d}  p90={tt[int(.9*len(tt))]:5d}  "
              f"max={tt[-1]:5d}  cierre_forzado={forz:.3f}")
    return ae


def par(titulo, sin, con, estratos=None):
    if not sin or not con:
        print(f"\n### {titulo}: falta alguna de las dos corridas, se salta")
        return
    qids = sorted(set(sin) & set(con))
    if not qids:
        print(f"\n### {titulo}: las dos corridas no comparten ningun qid")
        return
    print(f"\n### {titulo}  ({len(qids)} qid en comun)")
    a0 = resumen("sin presupuesto", [sin[q] for q in qids])
    a1 = resumen("con presupuesto", [con[q] for q in qids])

    b = sum(1 for q in qids if sin[q]["ok"] and not con[q]["ok"])
    c = sum(1 for q in qids if con[q]["ok"] and not sin[q]["ok"])
    p = mcnemar(b, c)
    sig = "significativo" if p < 0.05 else "NO significativo"
    print(f"\n  delta acc(elicit) = {a1 - a0:+.4f}   "
          f"solo sin={b}  solo con={c}   McNemar p={p:.4f} ({sig})")

    if not estratos:
        return
    print(f"\n  por quintil de dificultad (largo del razonamiento del base sin techo):")
    print(f"    {'estrato':22s} {'n':>4s} {'sin':>7s} {'con':>7s} {'delta':>7s} {'pal con':>8s}")
    for etiqueta, grupo in estratos:
        g = [q for q in grupo if q in sin and q in con]
        if not g:
            continue
        s = sum(sin[q]["ok"] for q in g) / len(g)
        k = sum(con[q]["ok"] for q in g) / len(g)
        w = sum(pal(con[q]) for q in g) / len(g)
        print(f"    {etiqueta:22s} {len(g):4d} {s:7.3f} {k:7.3f} {k-s:+7.3f} {w:8.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_full", default="eval_out/base/base_qwen35__original.jsonl")
    ap.add_argument("--base_techo", default="eval_out/sub500/base_qwen35_tb600__original.jsonl")
    ap.add_argument("--top_full", default="eval_out/top25_3ep_native__original.jsonl")
    ap.add_argument("--top_piso", default="eval_out/sub500/top25_3ep_native_tm1200__original.jsonl")
    args = ap.parse_args()

    bf, bt = leer(args.base_full), leer(args.base_techo)
    tf, tp = leer(args.top_full), leer(args.top_piso)

    # el proxy de dificultad se define UNA vez, sobre el base sin techo, y se
    # aplica igual a los dos pares para que sean comparables entre si.
    estratos = None
    if bf:
        orden = sorted(bf, key=lambda q: pal(bf[q]))
        k = len(orden) // 5
        estratos = []
        for i in range(5):
            g = orden[i * k:(i + 1) * k if i < 4 else len(orden)]
            estratos.append((f"Q{i+1} [{pal(bf[g[0]]):4d}-{pal(bf[g[-1]]):4d} pal]", g))

    par("A — TECHO · base con el presupuesto del SFT", bf, bt, estratos)
    par("B — PISO · top25 obligado a razonar mas", tf, tp, estratos)

    print("\n" + "-" * 70)
    print("Lectura de A: es una COTA INFERIOR. Los primeros N tokens del base son la")
    print("apertura de un argumento de ~3000, no un razonamiento corto planificado,")
    print("asi que el truncado forzado lo castiga de mas. Si aun asi no cae, la")
    print("longitud queda descartada como causa.")


if __name__ == "__main__":
    main()
