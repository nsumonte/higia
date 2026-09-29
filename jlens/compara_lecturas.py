#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compara QUE tiene activo cada checkpoint sobre los mismos casos clinicos.

El resultado de localizacion era estructural: donde cambian las matrices `J_l`.
Esto es su version funcional: donde cambia la **lectura**, es decir los tokens
que el modelo esta dispuesto a decir en cada capa.

Diseno: el **mismo prompt** para los tres modelos (el del base, para que la
unica variable sea el modelo), y cada modelo leido con **su propia lente** — la
lente es especifica del checkpoint, no se puede reusar la del base.

Se reportan dos cosas por capa:

  solape   Jaccard entre los top-k de dos modelos. Bajo = leen cosas distintas.
  tokens   los top-k de cada uno, para mirarlos a ojo.

El logit lens va como control: si su curva de solape es igual, la divergencia no
es del transporte sino de las activaciones sin mas.

    python shared/jlens/compara_lecturas.py --qids EU_0059,EU_0036,EU_0003
"""

from __future__ import annotations

import argparse
import json
import os

import torch

SUFIJO = "\n\nRespuesta: ("

MODELOS = {
    "BASE":  ("Qwen/Qwen3.5-9B",
              "/data/jlens/lenses/qwen35-9b_BASE/lens_es_med.pt"),
    "top25": ("/home/nvidia/higia/models/qwen35-9b_v4_top25_1ep/ckpt",
              "/data/jlens/lenses/qwen35-9b_v4_top25_1ep/lens_es_med.pt"),
    "full":  ("/home/nvidia/higia/models/qwen35-9b_v4_1ep/ckpt",
              "/data/jlens/lenses/qwen35-9b_v4_1ep/lens_es_med.pt"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompts", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/prompts.json")
    ap.add_argument("--eval_jsonl", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/qwen_base.jsonl")
    ap.add_argument("--qids", default="")
    ap.add_argument("--n_auto", type=int, default=40,
                    help="si no se pasan qids, usa los primeros N (excluyendo los de fiteo)")
    ap.add_argument("--capas", default="4,8,12,16,18,20,22,24,26,28,29,30")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--excluir_ids", default="/data/jlens/corpus/chatml_mcq_ids_de_fiteo.json")
    ap.add_argument("--out", default="/data/jlens/ejemplos/comparacion_lecturas.json")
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
    excluidos = set()
    if os.path.exists(args.excluir_ids):
        with open(args.excluir_ids) as fh:
            excluidos = set(json.load(fh)["question_ids"])

    if args.qids:
        qids = [q for q in args.qids.split(",") if q in items]
    else:
        qids = [q for q in sorted(items) if q not in excluidos][: args.n_auto]
    capas = [int(x) for x in args.capas.split(",")]
    print(f"[cmp] {len(qids)} casos · capas {capas}", flush=True)

    # lecturas[modelo][qid][lente][capa] = [tokens]
    lecturas: dict[str, dict] = {}
    for nombre, (ruta_modelo, ruta_lente) in MODELOS.items():
        if not os.path.exists(ruta_lente):
            print(f"[cmp] falta la lente de {nombre}, salto")
            continue
        print(f"[cmp] cargando {nombre} ...", flush=True)
        tok = transformers.AutoTokenizer.from_pretrained(ruta_modelo)
        hf = transformers.AutoModelForCausalLM.from_pretrained(
            ruta_modelo, dtype=torch.bfloat16
        ).to("cuda:0")
        model = jlens.from_hf(hf, tok)
        lente = jlens.JacobianLens.load(ruta_lente)
        caps = [l for l in capas if l in lente.source_layers]

        def top(logits):
            return [tok.decode([i]).strip() or "·"
                    for i in logits.float().topk(args.topk).indices.tolist()]

        por_caso = {}
        for i, qid in enumerate(qids):
            prompt = items[qid]["prompt"] + SUFIJO
            jl, _, _ = lente.apply(model, prompt, layers=caps, positions=[-1],
                                   max_seq_len=1024, use_jacobian=True)
            ll, _, _ = lente.apply(model, prompt, layers=caps, positions=[-1],
                                   max_seq_len=1024, use_jacobian=False)
            por_caso[qid] = {
                "jlens": {str(l): top(jl[l][0]) for l in caps},
                "logit": {str(l): top(ll[l][0]) for l in caps},
            }
            if (i + 1) % 10 == 0:
                print(f"[cmp]   {nombre} {i+1}/{len(qids)}", flush=True)
        lecturas[nombre] = por_caso
        del hf, model, lente
        torch.cuda.empty_cache()
        print(f"[cmp] {nombre} listo", flush=True)

    # --- solape por capa ---------------------------------------------------
    def jaccard(a: list[str], b: list[str]) -> float:
        sa, sb = set(a), set(b)
        return len(sa & sb) / len(sa | sb) if (sa | sb) else float("nan")

    pares = [("BASE", "full"), ("BASE", "top25"), ("top25", "full")]
    resumen = {"qids": qids, "capas": capas, "solape": {}}
    print("\n[cmp] solape Jaccard de los top-10, medio sobre los casos")
    for lente_tipo in ("jlens", "logit"):
        print(f"\n[cmp] --- {lente_tipo} ---")
        cab = "  ".join(f"{a}~{b:>6}" for a, b in pares)
        print(f"[cmp] capa   {cab}")
        resumen["solape"][lente_tipo] = {}
        for l in capas:
            fila, celdas = {}, []
            for a, b in pares:
                if a not in lecturas or b not in lecturas:
                    continue
                vals = [jaccard(lecturas[a][q][lente_tipo][str(l)],
                                lecturas[b][q][lente_tipo][str(l)])
                        for q in qids
                        if str(l) in lecturas[a][q][lente_tipo]
                        and str(l) in lecturas[b][q][lente_tipo]]
                if not vals:
                    continue
                m = sum(vals) / len(vals)
                fila[f"{a}~{b}"] = m
                celdas.append(f"{m:11.3f}")
            if celdas:
                print(f"[cmp] L{l:02d}   " + "  ".join(celdas))
            resumen["solape"][lente_tipo][str(l)] = fila

    resumen["lecturas"] = lecturas
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(resumen, fh, indent=1, ensure_ascii=False)
    print(f"\n[cmp] -> {args.out}")


if __name__ == "__main__":
    main()
