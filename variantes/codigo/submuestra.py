#!/usr/bin/env python3
"""
submuestra.py — arma un subconjunto representativo y APAREADO.
==============================================================
`eval_accuracy.py --n K` toma un PREFIJO del archivo (`Q = Q[:K]`), y como
las preguntas vienen ordenadas por `parent_numero` eso entrega un bloque
clusterizado por especialidad: las primeras ~120 son casi todas de
Otorrinolaringología y Oftalmología. Medido en el top25, ese prefijo dio
accuracy 0.733 contra 0.867 sobre el set completo. No es un subconjunto
comparable con nada.

Este script arma el subconjunto de otra forma:

  * muestreo con paso uniforme sobre los `parent_numero` ordenados, así que
    cubre todo el rango de especialidades;
  * el conjunto de padres se elige UNA vez y se aplica igual a todas las
    condiciones, de modo que el análisis apareado sigue siendo válido;
  * determinista: mismo n, mismo subconjunto.

Escribe `prompts/sub<N>_<condicion>_formatted.json`, que se le pasa al
harness como `--questions` normal, sin usar `--n`.

Uso:
  python3 tools/submuestra.py --n 200
  python3 tools/submuestra.py --n 200 --condiciones original noto noto_distractor
"""
import argparse
import json
import os

import rutas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True, help="preguntas por condición")
    ap.add_argument("--prompts_dir", default=str(rutas.PROMPTS))
    ap.add_argument("--condiciones", nargs="*", default=rutas.CONDICIONES)
    ap.add_argument("--prefijo", default=None,
                    help="prefijo de los archivos de salida (default: sub<N>)")
    args = ap.parse_args()

    prefijo = args.prefijo or f"sub{args.n}"

    # 1. el conjunto de padres se decide UNA vez, sobre `original`
    base = f"{args.prompts_dir}/preguntas_original_formatted.json"
    if not os.path.isfile(base):
        raise SystemExit(f"✗ falta {base}. Corre primero tools/make_prompts.sh")
    padres = sorted({q["parent_numero"] for q in json.load(open(base))})
    if args.n >= len(padres):
        elegidos = set(padres)
    else:
        paso = len(padres) / args.n
        elegidos = {padres[int(i * paso)] for i in range(args.n)}

    print(f">>> {len(elegidos)} padres elegidos con paso uniforme "
          f"(de {len(padres)} disponibles)")

    # 2. el mismo conjunto se aplica a todas las condiciones
    for cond in args.condiciones:
        origen = f"{args.prompts_dir}/preguntas_{cond}_formatted.json"
        if not os.path.isfile(origen):
            print(f"  ⚠ falta {origen}, se salta {cond}")
            continue
        items = [q for q in json.load(open(origen)) if q["parent_numero"] in elegidos]
        destino = f"{args.prompts_dir}/{prefijo}_{cond}_formatted.json"
        with open(destino, "w") as out:
            json.dump(items, out, ensure_ascii=False, indent=2)
        print(f"  ✓ {cond:16s} {len(items):5d} preguntas -> {destino}")

    # 3. control: la cobertura por especialidad del subconjunto vs el total
    todos = json.load(open(base))
    def dist(qs):
        d = {}
        for q in qs:
            d[q.get("especialidad", "")] = d.get(q.get("especialidad", ""), 0) + 1
        return d
    sub = dist([q for q in todos if q["parent_numero"] in elegidos])
    tot = dist(todos)
    print(f"\ncobertura por especialidad (subconjunto / total):")
    for esp in sorted(tot, key=lambda e: -tot[e])[:12]:
        print(f"  {esp or '(sin clasificar)':32s} {sub.get(esp, 0):4d} / {tot[esp]:4d}")


if __name__ == "__main__":
    main()
