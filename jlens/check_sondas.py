#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Valida el set de sondas antes de usarlo para medir.

La metrica discriminativa compara el puntaje de la respuesta correcta contra el
de las respuestas de todas las demas sondas, asi que **dos sondas no pueden
compartir el primer token de su respuesta**: la comparacion seria ambigua y la
accuracy quedaria artificialmente baja.

Comprueba tambien que el modelo de verdad "sabe" la respuesta: si el propio
modelo en su capa final no rankea alto el token esperado, la sonda no mide la
lente sino un hueco de conocimiento, y hay que sacarla.

    python shared/jlens/check_sondas.py --fix          # escribe sondas.json limpio
    python shared/jlens/check_sondas.py --check_modelo # ademas mide con el modelo (1 GPU)
"""

from __future__ import annotations

import argparse
import json
import os

RUTA_POR_DEFECTO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sondas.json")


# Se importa de merge_lens a proposito: el validador tiene que comprobar
# exactamente las mismas variantes que usa la metrica, o valida otra cosa.
from merge_lens import variantes_de_token  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sondas", default=RUTA_POR_DEFECTO)
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--fix", action="store_true", help="reescribe el JSON sin las sondas malas")
    ap.add_argument("--check_modelo", action="store_true",
                    help="mide el rango en la capa final del modelo (necesita 1 GPU)")
    ap.add_argument("--rango_max", type=int, default=5,
                    help="con --check_modelo, descarta sondas cuyo rango en el modelo sea peor")
    args = ap.parse_args()

    with open(args.sondas) as fh:
        datos = json.load(fh)
    sondas = datos["sondas"]
    print(f"[sondas] {len(sondas)} sondas en {args.sondas}")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path)

    # --- 1. colisiones de primer token ------------------------------------
    ids_por_sonda = [variantes_de_token(tok, s["respuesta"]) for s in sondas]
    dueno: dict[int, int] = {}
    colisiones: list[tuple[int, int, int]] = []
    for i, opts in enumerate(ids_por_sonda):
        for _, tid in opts:
            if tid in dueno and dueno[tid] != i:
                colisiones.append((dueno[tid], i, tid))
            else:
                dueno.setdefault(tid, i)

    descartar: set[int] = set()
    if colisiones:
        print(f"[sondas] {len(colisiones)} colisiones de primer token:")
        for a, b, tid in colisiones:
            print(f"           {sondas[a]['respuesta']!r} vs {sondas[b]['respuesta']!r} "
                  f"comparten {tid} ({tok.decode([tid])!r}) -> descarto la 2a")
            descartar.add(b)
    else:
        print("[sondas] sin colisiones de primer token")

    # Sondas marcadas a mano como descartadas.
    for i, s in enumerate(sondas):
        if s.get("categoria") == "descartada":
            descartar.add(i)

    # --- 2. ¿el modelo sabe la respuesta? ----------------------------------
    if args.check_modelo:
        import torch
        import transformers

        import jlens

        hf = transformers.AutoModelForCausalLM.from_pretrained(
            args.model_path, dtype=torch.bfloat16
        ).to("cuda:0")
        model = jlens.from_hf(hf, tok)
        print(f"\n[modelo] rango del token esperado en la salida real (descarto > {args.rango_max})")
        for i, s in enumerate(sondas):
            if i in descartar:
                continue
            ids = model.encode(s["prompt"], max_length=512)
            with torch.no_grad():
                out = model.forward(ids)
                h = out if torch.is_tensor(out) else out[0]
                logits = model.unembed(h[0, -1, :]).float()
            rango = min(
                int((logits > logits[tid]).sum().item()) + 1 for _, tid in ids_por_sonda[i]
            )
            top1 = tok.decode([int(logits.argmax())]).strip()
            marca = ""
            if rango > args.rango_max:
                descartar.add(i)
                marca = "  DESCARTADA"
            print(f"[modelo] {s['respuesta']:>20}  rango={rango:5d}  top1={top1!r}{marca}")

    # --- 3. resumen --------------------------------------------------------
    buenas = [s for i, s in enumerate(sondas) if i not in descartar]
    print(f"\n[sondas] {len(buenas)} buenas, {len(descartar)} descartadas")
    por_cat: dict[str, int] = {}
    for s in buenas:
        por_cat[s["categoria"]] = por_cat.get(s["categoria"], 0) + 1
    for cat, c in sorted(por_cat.items(), key=lambda kv: -kv[1]):
        print(f"           {c:3d}  {cat}")
    print(f"[sondas] azar de la metrica discriminativa = {1 / len(buenas):.1%}")

    if args.fix:
        datos["sondas"] = buenas
        with open(args.sondas, "w") as fh:
            json.dump(datos, fh, indent=1, ensure_ascii=False)
        print(f"[sondas] reescrito -> {args.sondas}")


if __name__ == "__main__":
    main()
