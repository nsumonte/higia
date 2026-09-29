#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""¿Sobrevive la ventaja del J-lens sobre el logit lens al puntuar palabra completa?

El resultado central de la fase 1 —el J-lens gana 4 a 12 veces al logit lens en
L08-L18— se midio puntuando cada candidata por su **primer token**. En el
experimento de idioma ese atajo resulto inflar el resultado 4x, asi que hay que
comprobar este tambien.

**Por que deberia estar bien.** Ahi la comparacion usa el MISMO pool de candidatas,
los mismos primeros tokens y las mismas sondas: lo unico que cambia entre las dos
lentes es el transporte. El sesgo de tokenizacion afecta a ambas por igual y se
cancela. Pero eso es un argumento, no una medicion.

**Metodo.** Un solo forward por (sonda, candidata) sobre `prompt + palabra`, y de
las activaciones grabadas se calculan **las dos lecturas a la vez**:

    J-lens     unembed(J_l @ h)
    logit lens unembed(h)

Puntuacion = logprob medio por token de la palabra completa, normalizado por
longitud. Se reporta tambien la version de primer token para ver la diferencia.

    python shared/jlens/verifica_jlens_vs_logit.py --n_sondas 60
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
    ap.add_argument("--sondas", default="/home/nvidia/higia/shared/jlens/sondas.json")
    ap.add_argument("--capas", default="8,12,16,20,24,28,30")
    ap.add_argument("--n_sondas", type=int, default=60,
                    help="sondas a puntuar; el pool de candidatas es siempre completo")
    ap.add_argument("--max_tok", type=int, default=6)
    ap.add_argument("--out", default="/data/jlens/verifica_jlens_vs_logit.json")
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))
    import transformers

    import jlens

    with open(args.sondas) as fh:
        sondas = json.load(fh)["sondas"]
    tok = transformers.AutoTokenizer.from_pretrained(args.model_path)

    # pool de candidatas: la secuencia completa de tokens de cada respuesta
    cand, usables = [], []
    for s in sondas:
        q = tok(" " + s["respuesta"], add_special_tokens=False).input_ids
        if q and len(q) <= args.max_tok:
            usables.append(s)
            cand.append(q)
    N = len(cand)
    sondas_eval = list(range(min(args.n_sondas, N)))
    largos = [len(q) for q in cand]
    print(f"[vf] pool de {N} candidatas · longitud media {sum(largos)/N:.2f} tokens · "
          f"de un token {sum(1 for l in largos if l==1)}/{N}")
    print(f"[vf] puntuando {len(sondas_eval)} sondas · azar MRR "
          f"{sum(1/r for r in range(1,N+1))/N:.4f}", flush=True)

    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16
    ).to("cuda:0")
    model = jlens.from_hf(hf, tok)
    lente = jlens.JacobianLens.load(args.lens)
    capas = [int(x) for x in args.capas.split(",") if int(x) in lente.source_layers]
    dev = next(hf.parameters()).device
    J = {l: lente.jacobians[l].to(dev).float() for l in capas}

    # acumuladores: [lente][criterio][capa]
    rr = {m: {c: {l: 0.0 for l in capas} for c in ("completa", "primer")}
          for m in ("jlens", "logit")}
    ac = {m: {c: {l: 0 for l in capas} for c in ("completa", "primer")}
          for m in ("jlens", "logit")}

    for i in sondas_eval:
        prompt = usables[i]["prompt"]
        pun = {m: {c: [] for c in ("completa", "primer")} for m in ("jlens", "logit")}
        for q in cand:
            k = len(q)
            texto = prompt + tok.decode(q)
            ids = model.encode(texto, max_length=512 + args.max_tok)
            with jlens.ActivationRecorder(model.layers, at=capas) as rec, torch.no_grad():
                model.forward(ids)
                # posiciones que predicen q[0..k-1]: las k anteriores a la ultima
                sel = slice(ids.shape[1] - k - 1, ids.shape[1] - 1)
                qt = torch.tensor(q, device=dev)
                idx = torch.arange(k, device=dev)
                for l in capas:
                    h = rec.activations[l][0, sel, :]                  # [k, d]
                    for m, x in (("jlens", h.float() @ J[l].T), ("logit", h.float())):
                        lg = model.unembed(x).float()                  # [k, V]
                        lp = torch.log_softmax(lg, dim=-1)
                        pun[m]["completa"].append(float(lp[idx, qt].mean()))
                        pun[m]["primer"].append(float(lp[0, qt[0]]))
        # los puntajes vienen intercalados por capa: se reordenan
        for m in ("jlens", "logit"):
            for c in ("completa", "primer"):
                v = pun[m][c]
                for li, l in enumerate(capas):
                    s = torch.tensor(v[li::len(capas)])
                    r = int((s > s[i]).sum()) + 1
                    rr[m][c][l] += 1.0 / r
                    ac[m][c][l] += r == 1
        if (i + 1) % 10 == 0:
            print(f"[vf]   {i+1}/{len(sondas_eval)}", flush=True)

    n = len(sondas_eval)
    print(f"\n[vf] MRR · PALABRA COMPLETA vs solo PRIMER TOKEN")
    print(f"[vf] {'capa':>5} | {'J-lens':>7} {'logit':>7} {'ratio':>6} | "
          f"{'J-lens':>7} {'logit':>7} {'ratio':>6}")
    resumen = {"n_sondas": n, "N_pool": N, "capas": capas, "por_capa": {}}
    for l in capas:
        cj, cl = rr["jlens"]["completa"][l] / n, rr["logit"]["completa"][l] / n
        pj, pl = rr["jlens"]["primer"][l] / n, rr["logit"]["primer"][l] / n
        rc = cj / cl if cl else float("inf")
        rp = pj / pl if pl else float("inf")
        resumen["por_capa"][str(l)] = {
            "completa": {"jlens": cj, "logit": cl, "ratio": rc},
            "primer": {"jlens": pj, "logit": pl, "ratio": rp}}
        print(f"[vf] L{l:02d}  | {cj:7.3f} {cl:7.3f} {rc:6.2f} | "
              f"{pj:7.3f} {pl:7.3f} {rp:6.2f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(resumen, fh, indent=2)
    print(f"\n[vf] -> {args.out}")
    print("[vf] Si el ratio J-lens/logit se mantiene con palabra completa, el resultado")
    print("[vf] de la fase 1 no dependia del atajo del primer token.")


if __name__ == "__main__":
    main()
