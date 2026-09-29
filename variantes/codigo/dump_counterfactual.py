#!/usr/bin/env python3
"""
dump_counterfactual.py — volcado compacto de las variantes counterfactual
para revisión clínica manual.

Por cada ítem imprime: la clave del original (para verificar que el
contrafactual realmente cambió la respuesta), el enunciado modificado,
sus alternativas, y lo que el generador declara haber modificado.

Uso:
  python3 dump_counterfactual.py --start 0 --end 60
"""
import argparse
import collections
import json
import re

import rutas

OPT = re.compile(r"^([a-e])\)\s*(.*)$", re.M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=str(rutas.V3))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=60)
    args = ap.parse_args()

    recs = collections.defaultdict(dict)
    for ln in open(args.inp):
        r = json.loads(ln)
        recs[r["parent_numero"]][r["variant_type"]] = r

    padres = sorted(p for p, d in recs.items() if "counterfactual" in d)
    for p in padres[args.start:args.end]:
        d = recs[p]
        cf, orig = d["counterfactual"], d["original"]
        try:
            meta = json.loads(cf["meta"]) if cf["meta"] else {}
        except json.JSONDecodeError:
            meta = {"_raw": cf["meta"]}

        opciones = OPT.findall(cf["pregunta"])
        stem = OPT.split(cf["pregunta"])[0].strip()

        print(f"### {p} [{cf.get('especialidad','')}] orig={orig['respuesta_correcta']} -> cf={cf['respuesta_correcta']}")
        print(stem)
        for letra, txt in opciones:
            print(f"  {letra}) {txt}")
        if meta.get("variable_modificada"):
            print(f"  MOD: {meta['variable_modificada']}")
        if meta.get("justificacion"):
            print(f"  JUS: {meta['justificacion']}")
        print()


if __name__ == "__main__":
    main()
