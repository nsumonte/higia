#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Diferencia de pesos por capa entre el base y cada checkpoint.

Responde dos cosas de una vez:

1. **El limite de congelamiento real de cada arm parcial**, medido en vez de
   asumido: las capas congeladas deben dar ||dW|| exactamente 0.
2. **La anomalia de L30** del analisis de J-lens: el SFT completo mueve el
   transporte de la ultima capa mas que el parcial pese a que ambos entrenaron
   la capa 31. Si ||dW_31(full)|| > ||dW_31(top25)||, la anomalia es de pesos,
   no del metodo.

Lee los safetensors capa por capa (sin cargar el modelo), asi que no toca GPU.

    python shared/jlens/weight_diff.py
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import torch
from safetensors import safe_open

BASE_SNAP = "/data/hf_cache/hub/models--Qwen--Qwen3.5-9B/snapshots"
CKPTS = {
    "v4_1ep":  "/home/nvidia/higia/models/qwen35-9b_v4_1ep/ckpt",
    "v4_3ep":  "/home/nvidia/higia/models/qwen35-9b_v4_3ep/ckpt",
    "top25":   "/home/nvidia/higia/models/qwen35-9b_v4_top25_1ep/ckpt",
    "top10":   "/data/higia_train/ckpts/higia_qwen3.5_9b_v4_top10_1ep/checkpoint-0-3732/tfmr",
    "top50":   "/data/higia_train/ckpts/higia_qwen3.5_9b_v4_top50_1ep/checkpoint-0-3732/tfmr",
}


def indice(d: str) -> dict[str, str]:
    """Mapea nombre de tensor -> fichero safetensors que lo contiene."""
    idx = os.path.join(d, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx) as fh:
            wm = json.load(fh)["weight_map"]
        return {k: os.path.join(d, v) for k, v in wm.items()}
    ficheros = sorted(glob.glob(os.path.join(d, "*.safetensors")))
    mapa = {}
    for f in ficheros:
        with safe_open(f, framework="pt") as h:
            for k in h.keys():
                mapa[k] = f
    return mapa


def normaliza(nombre: str) -> str:
    """Quita prefijos que difieren entre el repo base y nuestros checkpoints."""
    for p in ("model.language_model.", "model.model.", "model.", "language_model."):
        if nombre.startswith(p):
            return nombre[len(p):]
    return nombre


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_layers", type=int, default=32)
    ap.add_argument("--out", default="/data/jlens/weight_diff.json")
    args = ap.parse_args()

    snap = sorted(glob.glob(os.path.join(BASE_SNAP, "*")))[-1]
    print(f"[base] {snap}")
    idx_base = indice(snap)
    base_norm = {normaliza(k): (k, v) for k, v in idx_base.items()}

    resultados: dict[str, dict[int, float]] = {}
    for nombre, d in CKPTS.items():
        if not os.path.isdir(d):
            print(f"[{nombre}] NO EXISTE {d}, salto")
            continue
        idx_ck = indice(d)
        ck_norm = {normaliza(k): (k, v) for k, v in idx_ck.items()}
        por_capa: dict[int, float] = {}
        cache: dict[str, object] = {}

        def leer(fichero: str, clave: str) -> torch.Tensor:
            if fichero not in cache:
                cache.clear()
                cache[fichero] = safe_open(fichero, framework="pt")
            return cache[fichero].get_tensor(clave)

        for l in range(args.n_layers):
            pref = f"layers.{l}."
            claves = [k for k in ck_norm if k.startswith(pref)]
            num = den = 0.0
            for k in claves:
                if k not in base_norm:
                    continue
                kb, fb = base_norm[k]
                kc, fc = ck_norm[k]
                wb = leer(fb, kb).float()
                wc = leer(fc, kc).float()
                if wb.shape != wc.shape:
                    continue
                num += (wc - wb).pow(2).sum().item()
                den += wb.pow(2).sum().item()
            por_capa[l] = (num ** 0.5) / (den ** 0.5) if den else float("nan")
        resultados[nombre] = por_capa
        entrenadas = [l for l, v in por_capa.items() if v > 1e-9]
        congeladas = [l for l, v in por_capa.items() if v <= 1e-9]
        print(f"[{nombre}] entrenadas={entrenadas[:3]}..{entrenadas[-3:] if entrenadas else []} "
              f"({len(entrenadas)}) · congeladas={len(congeladas)}"
              + (f" -> limite en L{min(entrenadas)}" if entrenadas else ""))
        cache.clear()

    # --- informe -----------------------------------------------------------
    nombres = list(resultados)
    print("\n||dW|| / ||W|| por capa (0 exacto = congelada)")
    print("capa  " + "  ".join(f"{n:>10}" for n in nombres))
    for l in range(args.n_layers):
        fila = "  ".join(
            ("    0      " if resultados[n][l] <= 1e-9 else f"{resultados[n][l]:10.5f}  ")
            for n in nombres
        )
        print(f"L{l:02d}   {fila}")

    with open(args.out, "w") as fh:
        json.dump({n: {str(k): v for k, v in d.items()} for n, d in resultados.items()},
                  fh, indent=2)
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
