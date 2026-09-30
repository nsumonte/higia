#!/usr/bin/env python3
"""tabla_abierta.py — tabla de generacion abierta (NER *TEMIST + NUBes).

F1 leido de los contadores que los propios evaluadores escriben en cada
registro, NO recomputado:
  · *TEMIST -> campo `exacto`  = [tp, fp, fn] de span exacto
  · NUBes   -> campo `conteos` = {clase: [tp, fp, fn]}, macro sobre clases

Regla de la casa: una celda sin fichero, o con el fichero vacio, se imprime
`--` = SIN MEDIR. Nunca se rellena con cero ni con el valor de otra corrida.
"""
import json, os, sys, collections

DIR = sys.argv[1] if len(sys.argv) > 1 else "eval_out/abierta"
SETS = [("distemist", "ner"), ("symptemist", "ner"),
        ("drugtemist", "ner"), ("nubes", "nubes")]
MODELOS = [
    ("llama31_8",   "base comun de los medicos de 8B"),
    ("openbio8",    "medico 8B"),
    ("med42_8",     "medico 8B"),
    ("huatuo8",     "medico 8B"),
    ("biomistral7", "medico 7B"),
    ("lingshu7",    "medico 7B"),
    ("medgemma27",  "medico 27B"),
    ("llama_grpo",  "NUESTRO, tras GRPO"),
    ("qwen_grpo",   "NUESTRO, tras GRPO"),
]


def _f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return (2 * p * r / (p + r)) if p + r else 0.0


def puntuar(ruta, clase):
    if not os.path.exists(ruta):
        return None, 0, None
    tot = collections.defaultdict(lambda: [0, 0, 0])
    n = ok = 0
    for ln in open(ruta, encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        n += 1
        ok += bool(r.get("json_ok"))
        if clase == "nubes":
            for cl, c in (r.get("conteos") or {}).items():
                for i in range(3):
                    tot[cl][i] += c[i]
        else:
            c = r.get("exacto")
            if c:
                for i in range(3):
                    tot["ner"][i] += c[i]
    if not n:                      # fichero vacio = sin medir
        return None, 0, None
    f = (sum(_f1(*v) for v in tot.values()) / len(tot)) if tot else None
    return f, n, ok / n


filas = []
for m, que in MODELOS:
    cols, ns, oks = [], [], []
    for nom, clase in SETS:
        f, n, ok = puntuar(os.path.join(DIR, f"{m}_{nom}.jsonl"), clase)
        cols.append(f"{f:.4f}" if f is not None else "--")
        ns.append(n)
        if ok is not None:
            oks.append(ok)
    jv = f"{sum(oks)/len(oks):.3f}" if oks else "--"
    filas.append((m, que, cols, jv, ns))

print("| modelo | qué es | DisTEMIST | SympTEMIST | DrugTEMIST | NUBes | JSON válido |")
print("|---|---|---|---|---|---|---|")
for m, que, cols, jv, ns in filas:
    print(f"| {m} | {que} | " + " | ".join(cols) + f" | {jv} |")
print()
print("docs por celda (0 = sin medir):")
for m, que, cols, jv, ns in filas:
    print(f"  {m:<12} " + " ".join(f"{s}={n}" for (s, _), n in zip(SETS, ns)))
