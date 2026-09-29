#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Busca "palabras silenciosas" dentro del enunciado clinico de una pregunta.

La lectura en la posicion de elicitacion solo muestra el acto de responder. La
pregunta interesante es que lee la lente **mientras el modelo recorre el caso
clinico**: ¿aparecen entidades medicas (diagnosticos, farmacos) que el modelo
todavia no ha escrito?

Para cada posicion del prompt se toma el top-1 del J-lens en varias capas y se
marca la celda como **silenciosa** si el token leido:

  - es una palabra de >= 4 caracteres (no puntuacion ni fragmento),
  - no aparece en el prompt hasta esa posicion (no lo esta copiando),
  - y no es el token siguiente del prompt (no es simple prediccion local).

Eso deja lo que el modelo esta "disponiendo a decir" y aun no ha dicho. El
logit lens se calcula igual como control: si marca las mismas celdas, la lectura
no es especifica del J-lens.

    python shared/jlens/mcq_silencios.py --qids EU_0036,EU_0037
"""

from __future__ import annotations

import argparse
import json
import os
import re

import torch

SUFIJO = "\n\nRespuesta: ("


def es_palabra(s: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ一-鿿]{4,}", s.strip()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--lens", default="/data/jlens/lenses/qwen35-9b_BASE/lens_chatml_mcq_256.pt")
    ap.add_argument("--prompts", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/prompts.json")
    ap.add_argument("--eval_jsonl", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/qwen_base.jsonl")
    ap.add_argument("--qids", required=True)
    ap.add_argument("--capas", default="12,16,20,22,24,26,28,30")
    ap.add_argument("--out", default="/data/jlens/ejemplos/silencios.json")
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))

    import transformers

    import jlens

    with open(args.prompts) as fh:
        items = {it["question_id"]: it for it in json.load(fh)}
    verdad = {}
    with open(args.eval_jsonl) as fh:
        for linea in fh:
            r = json.loads(linea)
            verdad[r["qid"]] = r

    tok = transformers.AutoTokenizer.from_pretrained(args.model_path)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16
    ).to("cuda:0")
    model = jlens.from_hf(hf, tok)
    lente = jlens.JacobianLens.load(args.lens)
    capas = [int(x) for x in args.capas.split(",") if int(x) in lente.source_layers]

    salida = []
    for qid in args.qids.split(","):
        if qid not in items:
            print(f"[sil] {qid} no existe, salto")
            continue
        prompt = items[qid]["prompt"] + SUFIJO
        jl, _, ids = lente.apply(model, prompt, layers=capas, positions=None,
                                 max_seq_len=1024, use_jacobian=True)
        ll, _, _ = lente.apply(model, prompt, layers=capas, positions=None,
                               max_seq_len=1024, use_jacobian=False)
        seq = [tok.decode([int(t)]) for t in ids[0]]
        n = len(seq)
        prefijos = []
        acum = ""
        for t in seq:
            acum += t
            prefijos.append(acum.lower())

        celdas = []
        for p in range(n):
            siguiente = seq[p + 1].strip().lower() if p + 1 < n else ""
            for l in capas:
                for cual, datos in (("jlens", jl), ("logit", ll)):
                    t1 = tok.decode([int(datos[l][p].float().argmax())]).strip()
                    if not es_palabra(t1):
                        continue
                    if t1.lower() in prefijos[p]:
                        continue          # lo esta copiando del contexto
                    if t1.lower() == siguiente:
                        continue          # simple prediccion local
                    celdas.append({"pos": p, "capa": l, "lente": cual,
                                   "token_ctx": seq[p], "leido": t1})
        v = verdad.get(qid, {})
        salida.append({
            "qid": qid, "correcta": v.get("correct"),
            "pred": v.get("pred_elicit") or v.get("pred"), "ok": bool(v.get("ok")),
            "stem": items[qid].get("stem", ""), "opciones": items[qid].get("options", {}),
            "n_pos": n, "capas": capas,
            "silenciosas_jlens": [c for c in celdas if c["lente"] == "jlens"],
            "silenciosas_logit": [c for c in celdas if c["lente"] == "logit"],
        })
        nj = sum(1 for c in celdas if c["lente"] == "jlens")
        nl = sum(1 for c in celdas if c["lente"] == "logit")
        print(f"[sil] {qid}: {n} posiciones x {len(capas)} capas · "
              f"celdas silenciosas J-lens={nj} logit={nl}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(salida, fh, indent=1, ensure_ascii=False)
    print(f"[sil] -> {args.out}")


if __name__ == "__main__":
    main()
