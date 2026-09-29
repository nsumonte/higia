#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Figuras cualitativas con CONCEPTOS COMPLETOS, no fragmentos de token.

Las figuras anteriores mostraban el token top-1 de cada celda, y eso devuelve
fragmentos (`p`, `ins`, `mening`) porque el J-lens da una distribucion sobre el
siguiente token. Aqui la lectura se **restringe a un vocabulario clinico curado**
y se reporta el **concepto** ganador, que es una palabra completa.

Es legitimo puntuar por primer token en este caso: todos los candidatos viven en
el mismo pool, asi que el sesgo de tokenizacion es identico para todos y se
cancela (ver EXPERIMENTOS.md §7.2c). Lo que NO seria legitimo es comparar entre
pools distintos, como idiomas.

Dos salidas por caso:

  rejilla   capa x posicion, con el concepto top-1 de cada celda. Es la figura
            caracteristica del paper, pero legible.
  final     en la ultima posicion, donde SI se puede apendar texto, los top-k
            conceptos puntuados por **palabra completa** teacher-forced, que es
            la medida sin sesgo.

    python shared/jlens/figuras_conceptos.py --qids EU_0059,EU_0003,EU_0036
"""

from __future__ import annotations

import argparse
import json
import os

import torch

SUFIJO = "\n\nRespuesta: ("


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--lens", default="/data/jlens/lenses/qwen35-9b_BASE/lens_chatml_mcq_256.pt")
    ap.add_argument("--vocab", default="/home/nvidia/higia/shared/jlens/vocabulario_clinico.json")
    ap.add_argument("--prompts", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/prompts.json")
    ap.add_argument("--eval_jsonl", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/qwen_base.jsonl")
    ap.add_argument("--qids", required=True)
    ap.add_argument("--capas", default="8,12,16,20,22,24,26,28,30")
    ap.add_argument("--n_pos", type=int, default=16, help="ultimas posiciones de la rejilla")
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--sin_sufijo", action="store_true",
                    help="no añadir el sufijo de elicitacion (lectura sobre el enunciado)")
    ap.add_argument("--out", default="/data/jlens/figuras/conceptos.json")
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))
    import transformers

    import jlens

    with open(args.vocab) as fh:
        vocab = json.load(fh)["conceptos"]
    with open(args.prompts) as fh:
        items = {it["question_id"]: it for it in json.load(fh)}
    verdad = {}
    with open(args.eval_jsonl) as fh:
        for linea in fh:
            r = json.loads(linea)
            verdad[r["qid"]] = r

    tok = transformers.AutoTokenizer.from_pretrained(args.model_path)

    # dedup por primer token: si dos conceptos lo comparten, el argmax entre ellos
    # seria indistinguible. Se conserva el primero de la lista, que esta ordenada
    # poniendo delante los conceptos mas centrales.
    seqs, conceptos, vistos, choques = [], [], {}, []
    for c in vocab:
        q = tok(" " + c, add_special_tokens=False).input_ids
        if not q:
            continue
        if q[0] in vistos:
            choques.append((c, vistos[q[0]]))
            continue
        vistos[q[0]] = c
        conceptos.append(c)
        seqs.append(q)
    print(f"[fg] vocabulario: {len(conceptos)} conceptos usables de {len(vocab)} "
          f"({len(choques)} descartados por compartir primer token)")
    print(f"[fg] ejemplos descartados: " +
          ", ".join(f"{a}~{b}" for a, b in choques[:6]))
    T = torch.tensor([q[0] for q in seqs])

    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16
    ).to("cuda:0")
    model = jlens.from_hf(hf, tok)
    lente = jlens.JacobianLens.load(args.lens)
    capas = [int(x) for x in args.capas.split(",") if int(x) in lente.source_layers]
    dev = next(hf.parameters()).device
    J = {l: lente.jacobians[l].to(dev).float() for l in capas}

    salida = []
    for qid in args.qids.split(","):
        if qid not in items:
            print(f"[fg] {qid} no existe, salto")
            continue
        it = items[qid]
        prompt = it["prompt"] + ("" if args.sin_sufijo else SUFIJO)
        v = verdad.get(qid, {})

        # --- rejilla capa x posicion con conceptos completos ----------------
        jl, _, ids = lente.apply(model, prompt, layers=capas, positions=None,
                                 max_seq_len=1024, use_jacobian=True)
        n_pos = ids.shape[1]
        pos = list(range(max(0, n_pos - args.n_pos), n_pos))
        grid = {}
        for l in capas:
            fila = []
            for p in pos:
                s = jl[l][p].float()[T]
                fila.append(conceptos[int(s.argmax())])
            grid[str(l)] = fila

        # --- top-k en la ultima posicion, con palabra completa --------------
        # aqui SI se puede apendar, asi que se puntua teacher-forced sin sesgo
        pun = {l: [] for l in capas}
        for q in seqs:
            k = len(q)
            ids2 = model.encode(prompt + tok.decode(q), max_length=1024 + 8)
            with jlens.ActivationRecorder(model.layers, at=capas) as rec, torch.no_grad():
                model.forward(ids2)
                sel = slice(ids2.shape[1] - k - 1, ids2.shape[1] - 1)
                qt = torch.tensor(q, device=dev)
                idx = torch.arange(k, device=dev)
                for l in capas:
                    h = rec.activations[l][0, sel, :].float()
                    lp = torch.log_softmax(model.unembed(h @ J[l].T).float(), dim=-1)
                    pun[l].append(float(lp[idx, qt].mean()))
        top_final = {}
        for l in capas:
            t = torch.tensor(pun[l])
            orden = t.argsort(descending=True)[: args.topk]
            top_final[str(l)] = [[conceptos[int(j)], round(float(t[j]), 3)] for j in orden]

        salida.append({
            "qid": qid, "stem": it.get("stem", ""), "opciones": it.get("options", {}),
            "correcta": v.get("correct"), "pred": v.get("pred_elicit") or v.get("pred"),
            "ok": bool(v.get("ok")), "confianza": v.get("confidence"),
            "tokens": [tok.decode([int(ids[0, p])]) for p in pos],
            "capas": capas, "grid": grid, "top_final_palabra_completa": top_final,
        })
        print(f"[fg] {qid} listo · {len(pos)} posiciones × {len(capas)} capas", flush=True)

        # vista rapida por consola
        print(f"      correcta={v.get('correct')} pred={v.get('pred_elicit')} ok={v.get('ok')}")
        for l in capas:
            print(f"      L{l:02d} final: " +
                  " | ".join(f"{c}" for c, _ in top_final[str(l)][:5]))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"conceptos": conceptos, "casos": salida}, fh, indent=1, ensure_ascii=False)
    print(f"\n[fg] -> {args.out}")


if __name__ == "__main__":
    main()
