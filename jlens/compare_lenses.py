#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compara dos J-lens capa por capa.

Dos usos:

  idioma      misma red, corpus de fiteo distinto (es_med vs en_wiki). Si las
              lentes coinciden, la lente es una propiedad de la red y no del
              corpus, y se puede reusar una sola. Si no, hay que fitear en
              dominio.
  checkpoints misma familia de corpus, redes distintas (BASE vs v4 vs top25).
              Aqui la diferencia **es** el resultado: donde cambio el
              transporte al fine-tunear.

La escala de referencia la da `convergence_check.py`: una diferencia solo es
real si supera el ruido de muestreo de las propias lentes (el error
mitad-vs-mitad). Se puede pasar con --ruido_json para marcar automaticamente que
capas tienen diferencia significativa.

    python shared/jlens/compare_lenses.py \
        --a models/qwen35-9b_BASE/interp/jlens/lens_es_med.pt \
        --b models/qwen35-9b_BASE/interp/jlens/lens_en_wiki.pt \
        --ruido_json /data/jlens/qwen35-9b_BASE/es_med/convergencia.json
"""

from __future__ import annotations

import argparse
import json
import math
import os

import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--etiqueta_a", default="")
    ap.add_argument("--etiqueta_b", default="")
    ap.add_argument("--ruido_json", default="",
                   help="convergencia.json; usa err_relativo mitad-vs-mitad como umbral")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import jlens

    A = jlens.JacobianLens.load(args.a)
    B = jlens.JacobianLens.load(args.b)
    ea = args.etiqueta_a or os.path.basename(args.a)
    eb = args.etiqueta_b or os.path.basename(args.b)
    print(f"[cmp] A = {ea}  n_prompts={A.n_prompts}")
    print(f"[cmp] B = {eb}  n_prompts={B.n_prompts}")

    comunes = sorted(set(A.source_layers) & set(B.source_layers))
    if not comunes:
        raise SystemExit("las lentes no comparten capas fuente")
    if A.d_model != B.d_model:
        raise SystemExit(f"d_model distinto: {A.d_model} vs {B.d_model}")

    ruido: dict[str, float] = {}
    if args.ruido_json:
        with open(args.ruido_json) as fh:
            datos = json.load(fh)
        for capa, v in datos.get("mitades", {}).get("por_capa", {}).items():
            # El error de la lente completa es la mitad del de mitad-vs-mitad.
            ruido[str(capa)] = v["err_relativo"] / 2.0
        print(f"[cmp] umbral de ruido cargado para {len(ruido)} capas")

    print("\n[cmp] capa   coseno   err_relativo   ruido   veredicto")
    filas = {}
    for l in comunes:
        a = A.jacobians[l].flatten().double()
        b = B.jacobians[l].flatten().double()
        cos = (a @ b / (a.norm() * b.norm())).item()
        rel = ((a - b).norm() / ((a.norm() + b.norm()) / 2)).item()
        u = ruido.get(str(l))
        if u is None:
            veredicto = "-"
        elif rel > 3 * u:
            veredicto = "DISTINTAS"
        elif rel > u:
            veredicto = "dudoso"
        else:
            veredicto = "iguales"
        txt_u = f"{u:.4f}" if u is not None else "  -  "
        print(f"[cmp] L{l:02d}   {cos:.6f}   {rel:10.4f}   {txt_u}   {veredicto}")
        filas[l] = {"coseno": cos, "err_relativo": rel, "ruido": u, "veredicto": veredicto}

    cos_medio = sum(f["coseno"] for f in filas.values()) / len(filas)
    rel_medio = sum(f["err_relativo"] for f in filas.values()) / len(filas)
    print(f"\n[cmp] media sobre {len(filas)} capas: coseno={cos_medio:.6f} "
          f"err_relativo={rel_medio:.4f}")
    n_dist = sum(1 for f in filas.values() if f["veredicto"] == "DISTINTAS")
    if ruido:
        print(f"[cmp] capas con diferencia > 3x el ruido de muestreo: {n_dist}/{len(filas)}")

    resumen = {"a": args.a, "b": args.b, "n_prompts_a": A.n_prompts,
               "n_prompts_b": B.n_prompts, "coseno_medio": cos_medio,
               "err_relativo_medio": rel_medio, "capas_distintas": n_dist,
               "por_capa": {str(k): v for k, v in filas.items()}}
    ruta = args.out or f"/data/jlens/cmp_{os.path.basename(args.a)}_{os.path.basename(args.b)}.json"
    with open(ruta, "w") as fh:
        json.dump(resumen, fh, indent=2, ensure_ascii=False)
    print(f"[cmp] -> {ruta}")


if __name__ == "__main__":
    main()
