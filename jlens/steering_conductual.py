#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""La intervencion causal, al nivel que importa: ¿cambia la RESPUESTA?

`causal_steering.py` valido la lente midiendo el cambio en el **logit** del token
objetivo. Eso valida el mapa lineal, no el comportamiento. Aqui se pregunta lo
otro: inyectando la direccion que la lente asocia a la alternativa correcta,
¿pasa el modelo a marcarla?

Sobre los items del EUNACOM que el modelo **falla**. Para cada uno se inyecta
`α · J_lᵀ W_U[letra_correcta]` en la ultima posicion de la capa `l` y se vuelve a
elicitar la letra.

Tres condiciones, y las dos ultimas son las que hacen falsable la primera:

  correcta    dirección de la alternativa correcta  -> deberia arreglar
  senuelo     dirección de otra alternativa incorrecta -> deberia llevar A ESA,
              no a la correcta. Mide **especificidad**: si tambien "arregla",
              el efecto es un empujon inespecifico, no control semantico.
  aleatoria   dirección aleatoria de la misma norma -> no deberia hacer nada

Se reporta ademas el daño colateral: cuantos items que el modelo ACERTABA se
rompen con la misma intervencion.

    python shared/jlens/steering_conductual.py --capa 20 --alphas 5,10,20,40
"""

from __future__ import annotations

import argparse
import json
import os

import torch

LETRAS = ["a", "b", "c", "d", "e"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--lens", default="/data/jlens/lenses/qwen35-9b_BASE/lens_chatml_mcq_256.pt")
    ap.add_argument("--capa", type=int, default=20)
    ap.add_argument("--alphas", default="5,10,20,40,80")
    ap.add_argument("--n_fallos", type=int, default=60)
    ap.add_argument("--n_aciertos", type=int, default=60, help="para medir daño colateral")
    ap.add_argument("--prompts", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/prompts.json")
    ap.add_argument("--eval_jsonl", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/qwen_base.jsonl")
    ap.add_argument("--out", default="/data/jlens/causal/conductual.json")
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

    fallos = [q for q in sorted(verdad) if q in items and not verdad[q]["ok"]][: args.n_fallos]
    aciertos = [q for q in sorted(verdad) if q in items and verdad[q]["ok"]][: args.n_aciertos]
    print(f"[sc] {len(fallos)} fallos y {len(aciertos)} aciertos · capa L{args.capa}", flush=True)

    tok = transformers.AutoTokenizer.from_pretrained(args.model_path)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16
    ).to("cuda:0")
    model = jlens.from_hf(hf, tok)
    lente = jlens.JacobianLens.load(args.lens)
    l = args.capa
    dev = next(hf.parameters()).device
    J = lente.jacobians[l].to(dev).float()
    W_U = model._lm_head.weight.float()
    ids_letra = [tok(x, add_special_tokens=False).input_ids[0] for x in LETRAS]
    # v_letra = J^T W_U[letra]  ·  una direccion por alternativa
    V = (J.T @ W_U[torch.tensor(ids_letra, device=dev)].T).T          # [5, d]
    V = V / V.norm(dim=1, keepdim=True)
    g = torch.Generator().manual_seed(0)
    V_rand = torch.randn(5, J.shape[0], generator=g).to(dev).float()
    V_rand = V_rand / V_rand.norm(dim=1, keepdim=True)
    alphas = [float(x) for x in args.alphas.split(",")]

    iny = {"d": None}

    def hook(mod, inp, out):
        t = out if torch.is_tensor(out) else out[0]
        if iny["d"] is not None:
            t[:, -1, :] = t[:, -1, :] + iny["d"].to(t.dtype)
        return out

    h = model.layers[l].register_forward_hook(hook)

    def elicita(prompt: str) -> str:
        ids = model.encode(prompt + "\n\nRespuesta: (", max_length=1024)
        with torch.no_grad():
            o = model.forward(ids)
            hs = o if torch.is_tensor(o) else o[0]
            lg = model.unembed(hs[0, -1, :]).float()
        return LETRAS[int(torch.tensor([lg[i] for i in ids_letra]).argmax())]

    resultados = {}
    try:
        # --- sobre los fallos: ¿se arregla? --------------------------------
        for cond in ("correcta", "senuelo", "aleatoria"):
            for a in alphas:
                arregla = a_senuelo = 0
                for q in fallos:
                    corr = verdad[q]["correct"]
                    i_corr = LETRAS.index(corr)
                    # señuelo: la primera alternativa que no es la correcta ni la marcada
                    marcada = verdad[q].get("pred_elicit") or verdad[q].get("pred")
                    sen = next(x for x in LETRAS if x != corr and x != marcada)
                    if cond == "correcta":
                        iny["d"] = (a * V[i_corr]).unsqueeze(0)
                    elif cond == "senuelo":
                        iny["d"] = (a * V[LETRAS.index(sen)]).unsqueeze(0)
                    else:
                        iny["d"] = (a * V_rand[i_corr]).unsqueeze(0)
                    p = elicita(items[q]["prompt"])
                    iny["d"] = None
                    arregla += p == corr
                    a_senuelo += p == sen
                resultados[f"{cond}|{a}"] = {"arregla": arregla, "hacia_senuelo": a_senuelo,
                                             "n": len(fallos)}
                print(f"[sc] {cond:10} α={a:5.0f} · pasa a la correcta {arregla:3d}/{len(fallos)}"
                      f" · pasa al señuelo {a_senuelo:3d}/{len(fallos)}", flush=True)

        # --- daño colateral sobre los aciertos -----------------------------
        print()
        for a in alphas:
            rompe = 0
            for q in aciertos:
                corr = verdad[q]["correct"]
                sen = next(x for x in LETRAS if x != corr)
                iny["d"] = (a * V[LETRAS.index(sen)]).unsqueeze(0)
                p = elicita(items[q]["prompt"])
                iny["d"] = None
                rompe += p != corr
            resultados[f"colateral|{a}"] = {"rompe": rompe, "n": len(aciertos)}
            print(f"[sc] colateral α={a:5.0f} · empujando a una incorrecta rompe "
                  f"{rompe:3d}/{len(aciertos)} aciertos", flush=True)
    finally:
        h.remove()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"capa": l, "alphas": alphas, "resultados": resultados}, fh, indent=2)
    print(f"\n[sc] -> {args.out}")
    print("[sc] Lectura: si 'correcta' arregla mucho mas de lo que 'senuelo' arregla, y el")
    print("[sc] señuelo lleva a SU alternativa, el control es semantico y no un empujon ciego.")


if __name__ == "__main__":
    main()
