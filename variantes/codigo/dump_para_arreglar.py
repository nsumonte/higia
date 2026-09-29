#!/usr/bin/env python3
"""
dump_para_arreglar.py — muestra el texto completo de los counterfactual que
la revisión marcó como no usables, para poder reescribirlos.

Uso:
  python3 dump_para_arreglar.py --veredicto SIN_OPCION_CORRECTA
  python3 dump_para_arreglar.py --veredicto AMBIGUA --start 0 --end 12
"""
import argparse
import json

import rutas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variantes", default=str(rutas.V2))
    ap.add_argument("--revision", default=str(rutas.REV_CRUDA))
    ap.add_argument("--veredicto", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=999)
    ap.add_argument("--con_nota", action="store_true", help="imprime la nota de la revisión")
    args = ap.parse_args()

    objetivo = {}
    for ln in open(args.revision):
        r = json.loads(ln)
        if r["veredicto"] == args.veredicto:
            objetivo[r["parent"]] = r

    cf = {}
    for ln in open(args.variantes):
        d = json.loads(ln)
        if d["variant_type"] == "counterfactual" and d["parent_numero"] in objetivo:
            cf[d["parent_numero"]] = d

    for p in sorted(cf)[args.start:args.end]:
        d = cf[p]
        print(f"===== {p} [{d.get('especialidad','')}] clave actual: {d['respuesta_correcta']}")
        print(d["pregunta"])
        if args.con_nota and objetivo[p].get("nota"):
            print(f"  >> REPARO: {objetivo[p]['nota']}")
        print()


if __name__ == "__main__":
    main()
