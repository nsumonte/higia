#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Barras de error sobre las comparaciones de lentes, por jackknife de shards.

`compare_lenses.py` da el error relativo entre dos lentes, y para juzgarlo se
comparaba contra un "suelo de ruido" heuristico (~sqrt(2) x el error de una
lente, sacado de mitad-vs-mitad). Eso sirve para saber si UNA comparacion es
real, pero no para comparar DOS comparaciones entre si — que es justo lo que
pide el experimento de SFT parcial: ¿es err(BASE, top25) < err(BASE, full) en
las capas bajas, y >= en las altas?

Aqui se estima la incertidumbre directamente por **jackknife sobre shards**: la
replica i deja fuera el shard i de *todas* las lentes a la vez, de modo que la
diferencia queda **pareada** y el ruido del BASE, que es comun a las dos
comparaciones, se cancela en buena parte. Con n shards:

    theta_(i)  = estadistico calculado sin el shard i
    SE_jack    = sqrt( (n-1)/n * sum_i (theta_(i) - mean(theta_(.)))^2 )

Se reporta err(BASE, X) +- SE para cada checkpoint, y la diferencia
err(BASE, full) - err(BASE, top25) +- SE, que es el numero que decide.

    python shared/jlens/compare_ci.py \
        --base /data/jlens/qwen35-9b_BASE/es_med_n100_backup \
        --b    /data/jlens/qwen35-9b_v4_1ep/es_med \
        --c    /data/jlens/qwen35-9b_v4_top25_1ep/es_med \
        --etiqueta_b full --etiqueta_c top25
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os

import torch

PATRON = "lens_shard[0-9].pt"  # solo los 8 shards originales, no los de ampliacion


def cargar_shards(d: str, patron: str):
    import jlens

    rutas = sorted(glob.glob(os.path.join(d, patron)))
    if not rutas:
        raise SystemExit(f"sin shards {patron} en {d}")
    return [jlens.JacobianLens.load(r) for r in rutas]


def err_relativo(A, B, capas: list[int]) -> dict[int, float]:
    """||J_A - J_B|| / media de las normas, por capa."""
    out = {}
    for l in capas:
        a = A.jacobians[l].flatten().double()
        b = B.jacobians[l].flatten().double()
        out[l] = ((a - b).norm() / ((a.norm() + b.norm()) / 2)).item()
    return out


def se_jackknife(replicas: list[float]) -> float:
    n = len(replicas)
    if n < 2:
        return float("nan")
    m = sum(replicas) / n
    return math.sqrt((n - 1) / n * sum((r - m) ** 2 for r in replicas))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, help="dir de shards de la lente de referencia")
    ap.add_argument("--b", required=True, help="dir de shards del checkpoint B")
    ap.add_argument("--c", default="", help="dir de shards del checkpoint C (opcional)")
    ap.add_argument("--etiqueta_b", default="B")
    ap.add_argument("--etiqueta_c", default="C")
    ap.add_argument("--capas", default="0,4,8,12,16,20,22,24,26,28,30")
    ap.add_argument("--patron", default=PATRON)
    ap.add_argument("--out", default="/data/jlens/compare_ci.json")
    args = ap.parse_args()

    import jlens

    capas = [int(x) for x in args.capas.split(",")]
    sh = {"base": cargar_shards(args.base, args.patron),
          "b": cargar_shards(args.b, args.patron)}
    if args.c:
        sh["c"] = cargar_shards(args.c, args.patron)
    n = len(sh["base"])
    for k, v in sh.items():
        if len(v) != n:
            raise SystemExit(f"{k} tiene {len(v)} shards y base tiene {n}; el jackknife "
                             "pareado necesita el mismo numero")
    print(f"[ci] {n} shards por lente, {sum(l.n_prompts for l in sh['base'])} prompts, "
          f"capas {capas}")

    etiquetas = {"b": args.etiqueta_b, "c": args.etiqueta_c}
    claves = ["b"] + (["c"] if args.c else [])

    # Estadistico con todos los shards.
    completo = {k: jlens.JacobianLens.merge(sh[k]) for k in ["base"] + claves}
    err_full = {k: err_relativo(completo["base"], completo[k], capas) for k in claves}
    del completo

    # Replicas jackknife: la i-esima deja fuera el shard i de TODAS las lentes.
    reps: dict[str, dict[int, list[float]]] = {k: {l: [] for l in capas} for k in claves}
    dif_reps: dict[int, list[float]] = {l: [] for l in capas}
    for i in range(n):
        m = {k: jlens.JacobianLens.merge([s for j, s in enumerate(sh[k]) if j != i])
             for k in ["base"] + claves}
        e = {k: err_relativo(m["base"], m[k], capas) for k in claves}
        for k in claves:
            for l in capas:
                reps[k][l].append(e[k][l])
        if len(claves) == 2:
            for l in capas:
                dif_reps[l].append(e["b"][l] - e["c"][l])
        del m, e
        print(f"[ci] replica {i + 1}/{n} lista", flush=True)

    # --- informe -----------------------------------------------------------
    print(f"\n[ci] error relativo contra BASE, +- SE jackknife")
    cab = "  ".join(f"{etiquetas[k]:>18}" for k in claves)
    print(f"[ci] capa {cab}")
    filas = {}
    for l in capas:
        celdas = []
        filas[l] = {}
        for k in claves:
            se = se_jackknife(reps[k][l])
            filas[l][etiquetas[k]] = {"err": err_full[k][l], "se": se}
            celdas.append(f"{err_full[k][l]:8.4f} ±{se:6.4f}")
        print(f"[ci] L{l:02d}  " + "  ".join(celdas))

    if len(claves) == 2:
        print(f"\n[ci] diferencia {etiquetas['b']} - {etiquetas['c']} (pareada)")
        print("[ci] capa      dif      SE     dif/SE   veredicto")
        for l in capas:
            d = err_full["b"][l] - err_full["c"][l]
            se = se_jackknife(dif_reps[l])
            z = d / se if se and not math.isnan(se) else float("nan")
            if abs(z) >= 3:
                v = f"{etiquetas['b'] if d > 0 else etiquetas['c']} cambia MAS"
            elif abs(z) >= 2:
                v = "marginal"
            else:
                v = "indistinguible"
            filas[l]["diferencia"] = {"dif": d, "se": se, "z": z, "veredicto": v}
            print(f"[ci] L{l:02d}  {d:9.4f} {se:7.4f}  {z:8.2f}   {v}")
        print("\n[ci] |dif/SE| >= 3 se considera solido; 2-3 marginal; <2 indistinguible.")
        print("[ci] La diferencia es PAREADA: cada replica deja fuera el mismo shard en las")
        print("[ci] tres lentes, asi que el ruido del BASE (comun) se cancela en gran parte.")

    with open(args.out, "w") as fh:
        json.dump({"base": args.base, "b": args.b, "c": args.c, "n_shards": n,
                   "capas": capas, "por_capa": {str(k): v for k, v in filas.items()}},
                  fh, indent=2, ensure_ascii=False)
    print(f"\n[ci] -> {args.out}")


if __name__ == "__main__":
    main()
