#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""¿El punto de cruce del perfil de cambio sigue al limite de congelamiento?

Prediccion falsable. Al comparar el perfil por capa de `err(BASE, parcial)` con
el de `err(BASE, completo)`, hay una capa donde se cruzan: por debajo el SFT
completo cambia mas (movio todos los bloques) y por encima el parcial cambia
igual o mas (concentra la misma adaptacion en menos capas). Si ese cruce es una
lectura de **donde se entreno**, debe moverse con el limite de congelamiento,
medido en los pesos por `weight_diff.py`:

    top10 -> entrena desde L29     top25 -> desde L24     top50 -> desde L16

Con un solo arm el cruce podria ser una coincidencia; con tres, que sigan al
limite en el orden correcto es evidencia dificil de explicar de otro modo.

El cruce se localiza por interpolacion lineal del signo de la diferencia
`err(completo) - err(parcial)`, y se acompaña del z del jackknife pareado en las
capas vecinas para no leer un cruce que este dentro del ruido.

    python shared/jlens/cruce_vs_limite.py
"""

from __future__ import annotations

import argparse
import json
import os

LIMITES = {"top10": 29, "top25": 24, "top50": 16}


def cruce(capas: list[int], dif: list[float]) -> float | None:
    """Primera capa (interpolada) donde `dif` cambia de signo + a -."""
    for i in range(len(capas) - 1):
        a, b = dif[i], dif[i + 1]
        if a > 0 >= b:
            # interpolacion lineal entre capas[i] y capas[i+1]
            t = a / (a - b) if (a - b) != 0 else 0.0
            return capas[i] + t * (capas[i + 1] - capas[i])
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jsons", default="",
                    help="lista coma-separada nombre=ruta de compare_ci; vacio = por defecto")
    ap.add_argument("--out", default="/data/jlens/cruce_vs_limite.json")
    args = ap.parse_args()

    if args.jsons:
        fuentes = dict(p.split("=", 1) for p in args.jsons.split(","))
    else:
        fuentes = {k: f"/data/jlens/compare_ci_{k}.json" for k in LIMITES}

    print("arm     limite   cruce   dif en limite-4   veredicto")
    resumen = {}
    for nombre, ruta in fuentes.items():
        if not os.path.exists(ruta):
            print(f"{nombre:8} {LIMITES.get(nombre,'?'):>6}   (falta {os.path.basename(ruta)})")
            continue
        with open(ruta) as fh:
            d = json.load(fh)
        capas = sorted(int(k) for k in d["por_capa"])
        dif, z = [], {}
        for l in capas:
            e = d["por_capa"][str(l)]
            if "diferencia" not in e:
                raise SystemExit(f"{ruta} no trae la diferencia pareada; "
                                 "correr compare_ci.py con --c")
            dif.append(e["diferencia"]["dif"])
            z[l] = e["diferencia"]["z"]
        c = cruce(capas, dif)
        lim = LIMITES.get(nombre)
        # ¿el cruce esta sostenido por z significativos a ambos lados?
        izq = [l for l in capas if c is not None and l < c and abs(z[l]) >= 3]
        der = [l for l in capas if c is not None and l > c and abs(z[l]) >= 3]
        ok = bool(izq and der)
        delta = (lim - c) if (c is not None and lim is not None) else None
        txt_c = "sin cruce" if c is None else f"{c:.1f}"
        txt_d = "-" if delta is None else f"{delta:+.1f} capas"
        if c is None:
            veredicto = "el completo cambia mas en TODAS las capas"
        else:
            veredicto = "sostenido por z>=3 a ambos lados" if ok else "no sostenido"
        print(f"{nombre:8} {lim:>6}   {txt_c:>9}   {txt_d:>15}   {veredicto}")
        resumen[nombre] = {"limite": lim, "cruce": c, "delta_limite_menos_cruce": delta,
                           "sostenido": ok, "z_por_capa": z}

    cs = [(LIMITES[k], v["cruce"]) for k, v in resumen.items() if v["cruce"] is not None]
    if len(cs) >= 2:
        cs.sort()
        orden_ok = all(cs[i][1] < cs[i + 1][1] for i in range(len(cs) - 1))
        print(f"\nLos cruces {'SIGUEN' if orden_ok else 'NO siguen'} el orden de los limites "
              f"{[c[0] for c in cs]} -> {[round(c[1],1) for c in cs]}")
        resumen["orden_correcto"] = orden_ok

    with open(args.out, "w") as fh:
        json.dump(resumen, fh, indent=2, ensure_ascii=False)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
