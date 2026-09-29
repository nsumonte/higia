#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""¿Alcanzan 100 prompts para fitear el J-lens?

Upstream dice que la calidad "satura a ~100 prompts" y todas las lentes
publicadas se fitearon con 100, pero eso es una afirmacion sobre los modelos de
Anthropic / decoders densos, no sobre nuestro Qwen3.5-9B hibrido. Aqui se mide.

`J_l` es una **media** de Jacobianos por prompt, asi que su error cae como
1/sqrt(n) y la convergencia se puede medir sin fitear nada extra, reusando las
lentes por shard que ya estan en disco:

  1. mitad-vs-mitad: mergear los shards pares y los impares por separado da dos
     estimaciones independientes de ~n/2 prompts cada una. Su similitud coseno
     por capa acota el error de la lente completa.
  2. curva acumulada: mergear los primeros k shards (k=1..N) y comparar contra
     el merge completo da el error en funcion de n_prompts; ajustando
     err(n) = C/sqrt(n) se estima cuantos prompts harian falta para un error
     objetivo.
  3. con --validate: el rango del token esperado en las sondas en funcion de k.
     Es el test que decide, porque lo que importa no es la matriz sino la
     lectura: dos matrices con coseno 0.98 pueden dar rangos identicos.

    python shared/jlens/convergence_check.py --in_dir /data/jlens/qwen35-9b_BASE/es_med
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os

import torch


def coseno_y_relativo(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    """Coseno entre matrices vectorizadas y ||a-b|| / ((||a||+||b||)/2)."""
    av, bv = a.flatten().double(), b.flatten().double()
    cos = (av @ bv / (av.norm() * bv.norm())).item()
    rel = ((av - bv).norm() / ((av.norm() + bv.norm()) / 2)).item()
    return cos, rel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in_dir", required=True, help="dir con lens_shard*.pt")
    ap.add_argument("--capas", default="", help="capas a reportar; vacio = una cada 4")
    ap.add_argument("--err_objetivo", type=float, default=0.05,
                    help="error relativo objetivo para la extrapolacion 1/sqrt(n)")
    ap.add_argument("--validate", action="store_true",
                    help="mide el rango de las sondas vs k (necesita 1 GPU)")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--out", default="", help="JSON de salida; vacio = <in_dir>/convergencia.json")
    args = ap.parse_args()

    import jlens

    rutas = sorted(glob.glob(os.path.join(args.in_dir, "lens_shard*.pt")))
    if len(rutas) < 2:
        raise SystemExit(f"hacen falta >=2 shards en {args.in_dir}, hay {len(rutas)}")
    lentes = [jlens.JacobianLens.load(r) for r in rutas]
    n_total = sum(l.n_prompts for l in lentes)
    completa = jlens.JacobianLens.merge(lentes)
    print(f"[conv] {len(lentes)} shards, {n_total} prompts, "
          f"{len(completa.source_layers)} capas fuente")

    if args.capas:
        capas = [int(x) for x in args.capas.split(",")]
    else:
        capas = [l for l in completa.source_layers if l % 4 == 0]
    capas = [l for l in capas if l in completa.source_layers]

    resumen: dict = {"n_prompts": n_total, "n_shards": len(lentes), "capas": capas}

    # --- 1. mitad vs mitad -------------------------------------------------
    pares = jlens.JacobianLens.merge(lentes[0::2])
    impares = jlens.JacobianLens.merge(lentes[1::2])
    print(f"\n[mitades] {pares.n_prompts} vs {impares.n_prompts} prompts, independientes")
    print("[mitades] capa   coseno     err_relativo")
    mitades = {}
    for l in capas:
        cos, rel = coseno_y_relativo(pares.jacobians[l], impares.jacobians[l])
        mitades[l] = {"coseno": cos, "err_relativo": rel}
        print(f"[mitades] L{l:02d}   {cos:.6f}   {rel:.4f}")
    cos_medio = sum(v["coseno"] for v in mitades.values()) / len(mitades)
    rel_medio = sum(v["err_relativo"] for v in mitades.values()) / len(mitades)
    print(f"[mitades] media: coseno={cos_medio:.6f}  err_relativo={rel_medio:.4f}")
    resumen["mitades"] = {"por_capa": mitades, "coseno_medio": cos_medio,
                          "err_relativo_medio": rel_medio}

    # El error de dos medias independientes de n/2 se relaciona con el de la
    # media completa de n por un factor 1/2 (var de la diferencia = 2*var, y la
    # media completa tiene la mitad de varianza que cada mitad).
    err_completa = rel_medio / 2.0
    print(f"[mitades] => error relativo estimado de la lente de {n_total} prompts: "
          f"{err_completa:.4f}")
    resumen["err_relativo_estimado_completa"] = err_completa

    # --- 2. curva acumulada ------------------------------------------------
    print(f"\n[curva] k shards  n_prompts  coseno_vs_completa  err_rel_vs_completa")
    curva = []
    for k in range(1, len(lentes) + 1):
        parcial = jlens.JacobianLens.merge(lentes[:k])
        cos_k = sum(
            coseno_y_relativo(parcial.jacobians[l], completa.jacobians[l])[0] for l in capas
        ) / len(capas)
        rel_k = sum(
            coseno_y_relativo(parcial.jacobians[l], completa.jacobians[l])[1] for l in capas
        ) / len(capas)
        curva.append({"k": k, "n": parcial.n_prompts, "coseno": cos_k, "err_rel": rel_k})
        print(f"[curva]   {k:2d}       {parcial.n_prompts:4d}     {cos_k:.6f}          {rel_k:.4f}")
    resumen["curva_acumulada"] = curva

    # Ajuste err(n) = C/sqrt(n) con los puntos intermedios (k<N; el ultimo es 0
    # por construccion) y extrapolacion al error objetivo.
    puntos = [(p["n"], p["err_rel"]) for p in curva[:-1] if p["err_rel"] > 0]
    if puntos:
        # err(n) mide distancia a la media de n_total, no el error absoluto;
        # se usa solo como indicador de forma. La constante se estima con el
        # punto de mitad-vs-mitad, que si es independiente.
        C = err_completa * math.sqrt(n_total)
        n_necesario = (C / args.err_objetivo) ** 2
        print(f"\n[extrap] err(n) ~ {C:.3f}/sqrt(n)  (calibrado con mitad-vs-mitad)")
        print(f"[extrap] err({n_total}) = {err_completa:.4f}")
        for n in (n_total, 2 * n_total, 3 * n_total, 5 * n_total):
            print(f"[extrap]   n={n:5d} -> err ~ {C / math.sqrt(n):.4f}")
        print(f"[extrap] para err={args.err_objetivo}: n ~ {n_necesario:.0f} prompts")
        resumen["extrapolacion"] = {"C": C, "err_objetivo": args.err_objetivo,
                                    "n_necesario": n_necesario}

    # --- 3. estabilidad de la lectura --------------------------------------
    if args.validate:
        import transformers

        from merge_lens import SONDAS, mejor_rango, variantes_de_token

        tok = transformers.AutoTokenizer.from_pretrained(args.model_path)
        hf = transformers.AutoModelForCausalLM.from_pretrained(
            args.model_path, dtype=torch.bfloat16
        ).to("cuda:0")
        model = jlens.from_hf(hf, tok)

        ks = sorted({1, 2, 4, len(lentes) // 2, len(lentes)})
        ks = [k for k in ks if 1 <= k <= len(lentes)]
        capas_val = [l for l in capas if l >= max(capas) - 8] or capas[-2:]
        print(f"\n[lectura] rango del token esperado vs k (capas {capas_val})")
        lecturas = []
        parciales = {k: jlens.JacobianLens.merge(lentes[:k]) for k in ks}
        for prompt, esperado in SONDAS:
            opciones = variantes_de_token(tok, esperado)
            fila = {"prompt": prompt, "esperado": esperado, "por_k": {}}
            print(f"\n[lectura] {esperado!r}")
            print("[lectura]   k  n_prompts  " + "  ".join(f"L{l:02d}" for l in capas_val))
            for k in ks:
                lente_k = parciales[k]
                jl, _, _ = lente_k.apply(
                    model, prompt, layers=capas_val, positions=[-1], use_jacobian=True
                )
                rangos = [mejor_rango(jl[l][0].float(), opciones)[0] for l in capas_val]
                fila["por_k"][k] = {"n": lente_k.n_prompts,
                                    "rangos": dict(zip(map(str, capas_val), rangos))}
                print(f"[lectura]  {k:2d}     {lente_k.n_prompts:4d}     "
                      + "  ".join(f"{r:5d}" for r in rangos))
            lecturas.append(fila)
        resumen["lectura_vs_k"] = {"ks": ks, "capas": capas_val, "sondas": lecturas}

        # ¿Cambia la lectura entre la mitad y el total?
        k_mitad, k_full = ks[-2], ks[-1]
        iguales = sum(
            1
            for f in lecturas
            for l in map(str, capas_val)
            if f["por_k"][k_mitad]["rangos"][l] == f["por_k"][k_full]["rangos"][l]
        )
        total = len(lecturas) * len(capas_val)
        print(f"\n[lectura] rango identico entre k={k_mitad} "
              f"({parciales[k_mitad].n_prompts} prompts) y k={k_full} "
              f"({parciales[k_full].n_prompts}): {iguales}/{total}")
        resumen["lectura_vs_k"]["rangos_identicos_mitad_vs_total"] = [iguales, total]

    ruta = args.out or os.path.join(args.in_dir, "convergencia.json")
    with open(ruta, "w") as fh:
        json.dump(resumen, fh, indent=2, ensure_ascii=False)
    print(f"\n[conv] resumen -> {ruta}")


if __name__ == "__main__":
    main()
