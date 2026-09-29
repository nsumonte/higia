#!/usr/bin/env python3
"""
comparar_merges.py — evalua un merge por CLASE de pregunta, no por accuracy
global sobre el subconjunto.
============================================================================
La accuracy global sobre el subconjunto diagnostico no significa nada: el
subconjunto esta deliberadamente sesgado hacia lo dificil, y su composicion
(cuantas REGRESION, cuantas IMPOSIBLE) es un artefacto de como se construyo.
Lo que se mide es, dentro de cada clase:

  REGRESION   cuantas RECUPERA el merge. Es el objetivo.
  GANANCIA    cuantas CONSERVA. Es la restriccion: un merge que recupera
              regresiones tirando hacia el base y de paso pierde las
              ganancias solo se movio por la recta.
  TODOS_OK    cuantas ROMPE de la muestra de control. Extrapolado a las 969
              de la clase completa, es el coste oculto del merge.
  IMPOSIBLE   cuantas resuelve. Suele ser 0; si un merge resuelve varias,
              vale la pena mirar si esos items tenian la clave mal.

Al final estima la accuracy sobre las 1229 completas proyectando cada tasa
sobre el tamaño real de su clase. Es una ESTIMACION, con el error dominado
por la muestra de control (100 de 969); se marca como tal.

Uso:
  python3 tools/comparar_merges.py                       # todos los que haya
  python3 tools/comparar_merges.py --merges wise50 ties
"""
import argparse
import glob
import json
import math
import os


def leer(path):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(path) if l.strip()}


def wilson(k, n):
    """IC 95% de una proporcion. Con n=100 y k pequeño, lo normal miente."""
    if n == 0:
        return (0.0, 0.0)
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--particion", default="eval_out/particion_original.json")
    ap.add_argument("--dir", default="eval_out/dificiles")
    ap.add_argument("--merges", nargs="*", default=None)
    ap.add_argument("--cond", default="original")
    args = ap.parse_args()

    if not os.path.isfile(args.particion):
        raise SystemExit(f"✗ falta {args.particion}; corre tools/particion.py primero")
    P = json.load(open(args.particion))
    clases = P["clases"]
    control = set(P["control"])
    clase_de = {q: c for c in clases for q in clases[c]}

    rutas = sorted(glob.glob(os.path.join(args.dir, f"*__{args.cond}.jsonl")))
    if args.merges:
        rutas = [r for r in rutas
                 if os.path.basename(r).split("__")[0] in args.merges]
    if not rutas:
        raise SystemExit(f"✗ no hay resultados en {args.dir}/*__{args.cond}.jsonl")

    # baselines: los modelos de la particion, restringidos al subconjunto
    base_res = {e: leer(p) for e, p in P["modelos"].items()}
    ref = P["referencia"]

    n_clase = {c: len(clases[c]) for c in clases}
    print(f"clases completas: " + "  ".join(f"{c}={n_clase[c]}" for c in
                                            ["REGRESION", "GANANCIA", "IMPOSIBLE", "TODOS_OK"]))
    print(f"control de TODOS_OK evaluado: {len(control)} de {n_clase['TODOS_OK']}\n")

    filas = []
    for r in rutas:
        nombre = os.path.basename(r).split("__")[0]
        R = leer(r)
        cnt = {c: [0, 0] for c in ["REGRESION", "GANANCIA", "IMPOSIBLE", "TODOS_OK"]}
        for q, fila in R.items():
            c = clase_de.get(q)
            if c is None:
                continue
            if c == "TODOS_OK" and q not in control:
                continue
            cnt[c][1] += 1
            cnt[c][0] += bool(fila["ok"])
        filas.append((nombre, cnt))

    enc = f"{'modelo':12s} {'REGRESION recup.':>18s} {'GANANCIA cons.':>16s} {'CONTROL intacto':>17s} {'IMPOSIBLE':>11s}"
    print(enc)
    print("-" * len(enc))
    # los propios modelos de la particion, como referencia
    for e, res in base_res.items():
        cnt = {c: [0, 0] for c in cnt}
        for q, fila in res.items():
            c = clase_de.get(q)
            if c is None or (c == "TODOS_OK" and q not in control):
                continue
            cnt[c][1] += 1
            cnt[c][0] += bool(fila["ok"])
        print(f"{('['+e+']'):12s} "
              f"{cnt['REGRESION'][0]:6d}/{cnt['REGRESION'][1]:<11d}"
              f"{cnt['GANANCIA'][0]:6d}/{cnt['GANANCIA'][1]:<9d}"
              f"{cnt['TODOS_OK'][0]:7d}/{cnt['TODOS_OK'][1]:<9d}"
              f"{cnt['IMPOSIBLE'][0]:5d}/{cnt['IMPOSIBLE'][1]:<5d}")
    print("-" * len(enc))
    for nombre, cnt in filas:
        print(f"{nombre:12s} "
              f"{cnt['REGRESION'][0]:6d}/{cnt['REGRESION'][1]:<11d}"
              f"{cnt['GANANCIA'][0]:6d}/{cnt['GANANCIA'][1]:<9d}"
              f"{cnt['TODOS_OK'][0]:7d}/{cnt['TODOS_OK'][1]:<9d}"
              f"{cnt['IMPOSIBLE'][0]:5d}/{cnt['IMPOSIBLE'][1]:<5d}")

    print(f"\nACCURACY ESTIMADA sobre las 1229, proyectando cada clase a su tamaño real")
    print(f"(el error lo domina el control: {len(control)} de {n_clase['TODOS_OK']})")
    print(f"  {'modelo':12s} {'estimada':>10s}   {'IC95 por el control':>22s}")
    for e, res in list(base_res.items()):
        pass
    for nombre, cnt in filas:
        est = 0
        for c in ["REGRESION", "GANANCIA", "IMPOSIBLE", "TODOS_OK"]:
            k, n = cnt[c]
            if n:
                est += (k / n) * n_clase[c]
        k, n = cnt["TODOS_OK"]
        lo, hi = wilson(k, n)
        otras = sum((cnt[c][0] / cnt[c][1]) * n_clase[c]
                    for c in ["REGRESION", "GANANCIA", "IMPOSIBLE"] if cnt[c][1])
        tot = sum(n_clase.values())
        print(f"  {nombre:12s} {est/tot:10.4f}   "
              f"[{(otras+lo*n_clase['TODOS_OK'])/tot:.4f}, "
              f"{(otras+hi*n_clase['TODOS_OK'])/tot:.4f}]")
    print(f"\n  referencia medida sobre las 1229: " + "  ".join(
        f"{e}={sum(r[q]['ok'] for q in r)/len(r):.4f}" for e, r in base_res.items()))


if __name__ == "__main__":
    main()
