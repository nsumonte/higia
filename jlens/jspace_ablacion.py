#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""EXP 2 · ¿Existe J-space en esta arquitectura hibrida?

Es la afirmacion central del paper de Anthropic —que las representaciones
verbalizables ocupan un subespacio privilegiado de baja dimension— y nadie la ha
probado sobre atencion lineal / Gated DeltaNet.

La mitad estructural ya esta medida: el **rango efectivo** de `J_l` (participation
ratio del espectro) crece dos ordenes de magnitud con la profundidad — 9 en L00,
33 en L08, 133 en L16, 2451 en L29. En capas bajas los 4096 canales del residual
se transportan por un cuello de unas pocas decenas de dimensiones, y son
justamente las capas donde el J-lens gana 4-12x al logit lens. Eso encaja con las
"pocas docenas de conceptos" del paper, con la matizacion de que el cuello esta
**abajo**, no repartido.

La mitad causal es esta: se hace SVD de `J_l`, se proyecta fuera de `h_l` la
componente en las top-k direcciones **derechas** (las que el transporte
realmente usa) y se mide que se rompe:

  perplejidad  sobre prosa medica -> la fluidez deberia sobrevivir
  MCQ          accuracy por elicitacion -> deberia caer
  sondas       lectura de conceptos -> deberia caer

Control obligatorio: ablacionar un subespacio **aleatorio de la misma dimension**.
Sin el, cualquier caida se explica por "le quitamos k dimensiones al residual".

    python shared/jlens/jspace_ablacion.py --capa 16 --k 133
"""

from __future__ import annotations

import argparse
import json
import os

import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--lens", default="/data/jlens/lenses/qwen35-9b_BASE/lens_es_med.pt")
    ap.add_argument("--capa", type=int, default=16)
    ap.add_argument("--k", type=int, default=0, help="0 = usar el rango efectivo de la capa")
    ap.add_argument("--n_mcq", type=int, default=120)
    ap.add_argument("--n_ppl", type=int, default=40)
    ap.add_argument("--sondas", default="/home/nvidia/higia/shared/jlens/sondas.json")
    ap.add_argument("--corpus_ppl", default="/data/jlens/corpus/fit_es_medico_100.json")
    ap.add_argument("--prompts_mcq", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/prompts.json")
    ap.add_argument("--eval_jsonl", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/qwen_base.jsonl")
    ap.add_argument("--out", default="/data/jlens/causal/jspace.json")
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))
    import transformers

    import jlens

    tok = transformers.AutoTokenizer.from_pretrained(args.model_path)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16
    ).to("cuda:0")
    model = jlens.from_hf(hf, tok)
    lente = jlens.JacobianLens.load(args.lens)
    l = args.capa
    dev = next(hf.parameters()).device

    J = lente.jacobians[l].float()
    U, S, Vh = torch.linalg.svd(J.double())
    p = (S ** 2) / (S ** 2).sum()
    pr = float(1.0 / (p ** 2).sum())
    k = args.k or max(8, int(round(pr)))
    print(f"[js] L{l} · rango efectivo {pr:.1f} · ablacionando k={k} de {J.shape[0]}", flush=True)

    # Vh[:k] son las direcciones DERECHAS: el subespacio de entrada que el
    # transporte realmente usa. Se proyecta fuera de h_l.
    Vk = Vh[:k].to(dev).float()                                  # [k, d]
    g = torch.Generator().manual_seed(0)
    R = torch.linalg.qr(torch.randn(J.shape[0], k, generator=g))[0].T.to(dev).float()

    modo = {"P": None}

    def hook(mod, inp, out):
        t = out if torch.is_tensor(out) else out[0]
        P = modo["P"]
        if P is not None:
            x = t.float()
            x = x - (x @ P.T) @ P
            t.copy_(x.to(t.dtype))
        return out

    handle = model.layers[l].register_forward_hook(hook)

    # ---------------- perplejidad ----------------
    with open(args.corpus_ppl) as fh:
        textos = json.load(fh)[: args.n_ppl]

    def perplejidad() -> float:
        tot, n = 0.0, 0
        for t in textos:
            ids = model.encode(t, max_length=192)
            with torch.no_grad():
                o = model.forward(ids)
                hs = o if torch.is_tensor(o) else o[0]
                lg = model.unembed(hs[0]).float()
            lp = torch.log_softmax(lg[:-1], -1)
            tgt = ids[0, 1:]
            tot += float(-lp[torch.arange(len(tgt)), tgt].sum().item())
            n += len(tgt)
        return float(torch.exp(torch.tensor(tot / n)))

    # ---------------- MCQ por elicitacion ----------------
    with open(args.prompts_mcq) as fh:
        items = json.load(fh)
    verdad = {}
    with open(args.eval_jsonl) as fh:
        for linea in fh:
            r = json.loads(linea)
            verdad[r["qid"]] = r
    mcq = [it for it in items if it["question_id"] in verdad][: args.n_mcq]
    letras = [tok(x, add_special_tokens=False).input_ids[0] for x in "abcde"]

    def acc_mcq() -> float:
        ok = 0
        for it in mcq:
            ids = model.encode(it["prompt"] + "\n\nRespuesta: (", max_length=1024)
            with torch.no_grad():
                o = model.forward(ids)
                hs = o if torch.is_tensor(o) else o[0]
                lg = model.unembed(hs[0, -1, :]).float()
            pred = "abcde"[int(torch.tensor([lg[i] for i in letras]).argmax())]
            ok += pred == verdad[it["question_id"]]["correct"]
        return ok / len(mcq)

    # ---------------- lectura de sondas ----------------
    with open(args.sondas) as fh:
        sondas = json.load(fh)["sondas"]
    ids_s = [tok(" " + s["respuesta"], add_special_tokens=False).input_ids[0] for s in sondas]
    T = torch.tensor(ids_s, device=dev)

    def acc_sondas() -> float:
        ok = 0
        for i, s in enumerate(sondas):
            ids = model.encode(s["prompt"], max_length=512)
            with torch.no_grad():
                o = model.forward(ids)
                hs = o if torch.is_tensor(o) else o[0]
                lg = model.unembed(hs[0, -1, :]).float()
            ok += int(lg[T].argmax()) == i
        return ok / len(sondas)

    resultados = {}
    for nombre, P in (("sin ablacion", None), ("J-space", Vk), ("aleatorio", R)):
        modo["P"] = P
        ppl = perplejidad()
        acc = acc_mcq()
        son = acc_sondas()
        resultados[nombre] = {"ppl": ppl, "acc_mcq": acc, "acc_sondas": son}
        print(f"[js] {nombre:14} ppl={ppl:9.2f}  acc_mcq={acc:6.1%}  acc_sondas={son:6.1%}",
              flush=True)
    handle.remove()

    base = resultados["sin ablacion"]
    print(f"\n[js] caidas relativas respecto de sin ablacion:")
    for nombre in ("J-space", "aleatorio"):
        r = resultados[nombre]
        print(f"[js] {nombre:11}  ppl x{r['ppl']/base['ppl']:6.2f}  "
              f"acc_mcq {r['acc_mcq']-base['acc_mcq']:+.1%}  "
              f"acc_sondas {r['acc_sondas']-base['acc_sondas']:+.1%}")
    print("\n[js] La afirmacion del paper se sostiene si ablacionar el J-space daña las")
    print("[js] tareas MUCHO mas que un subespacio aleatorio de la misma dimension, y")
    print("[js] daña la fluidez comparativamente poco.")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"capa": l, "k": k, "rango_efectivo": pr, "resultados": resultados},
                  fh, indent=2)
    print(f"[js] -> {args.out}")


if __name__ == "__main__":
    main()
