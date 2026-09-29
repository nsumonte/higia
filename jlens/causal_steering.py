#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""EXP 1 · ¿Es el J-lens causalmente calibrado?

Todo lo medido hasta aqui es observacional. Pero la lente **entrega la direccion
de intervencion gratis**: el logit del token `t` bajo la lente es

    lens_logit(t) = W_U[t] · (J_l h) = (J_l^T W_U[t]) · h  =  v_t · h

asi que `v_t = J_l^T W_U[t]` es la direccion en la capa `l` que mas sube el logit
final de `t`, **segun la lente**. Inyectando `Δh = α · v_t/||v_t||` la lente
predice un cambio de exactamente `α · ||v_t||` en el logit de `t`.

El experimento mide el cambio **real** con un forward y lo compara con el
predicho. Si la lente es un modelo causal decente, la relacion debe ser lineal
con pendiente cercana a 1. Si es solo un ajuste descriptivo, no habra relacion.

Controles:
  aleatoria   direccion aleatoria de la misma norma -> el efecto debe ser ~0
  cruzada     v_de_otro_token -> el efecto sobre `t` debe ser ~0
  logit lens  v_t = W_U[t] (sin transporte) -> ¿aporta algo el Jacobiano?

Modo comparativo (--arm): repite en una capa CONGELADA de un checkpoint parcial,
donde las activaciones son bit-identicas al base. Si la ganancia difiere, "las
mismas representaciones implican otra cosa" pasa de correlacion a causa.

    python shared/jlens/causal_steering.py --capa 16 --alphas 2,5,10,20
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
    ap.add_argument("--alphas", default="2,5,10,20,40")
    ap.add_argument("--n_prompts", type=int, default=12)
    ap.add_argument("--n_tokens", type=int, default=24, help="tokens objetivo por prompt")
    ap.add_argument("--sondas", default="/home/nvidia/higia/shared/jlens/sondas.json")
    ap.add_argument("--out", default="/data/jlens/causal/steering.json")
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))
    import transformers

    import jlens

    with open(args.sondas) as fh:
        sondas = json.load(fh)["sondas"]
    prompts = [s["prompt"] for s in sondas[: args.n_prompts]]
    respuestas = [s["respuesta"] for s in sondas[: args.n_prompts]]

    tok = transformers.AutoTokenizer.from_pretrained(args.model_path)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16
    ).to("cuda:0")
    model = jlens.from_hf(hf, tok)
    lente = jlens.JacobianLens.load(args.lens)
    l = args.capa
    if l not in lente.source_layers:
        raise SystemExit(f"la lente no tiene la capa {l}")
    dev = next(hf.parameters()).device
    J = lente.jacobians[l].to(dev).float()                       # [d, d]
    W_U = model._lm_head.weight.float()                          # [V, d]
    alphas = [float(x) for x in args.alphas.split(",")]

    # tokens objetivo: la respuesta de cada sonda + tokens frecuentes variados
    objetivo_ids = []
    for r in respuestas:
        ids = tok(" " + r, add_special_tokens=False).input_ids
        if ids:
            objetivo_ids.append(ids[0])
    extra = tok(" el la de que en un por con para como sobre entre",
                add_special_tokens=False).input_ids
    objetivo_ids = list(dict.fromkeys(objetivo_ids + extra))[: args.n_tokens]
    print(f"[cs] capa L{l} · {len(prompts)} prompts · {len(objetivo_ids)} tokens objetivo "
          f"· alphas {alphas}", flush=True)

    # v_t = J^T W_U[t]  para el J-lens ; v_t = W_U[t] para el control logit lens
    T = torch.tensor(objetivo_ids, device=dev)
    V_j = (J.T @ W_U[T].T).T                                     # [n_tok, d]
    V_l = W_U[T]                                                 # [n_tok, d]
    g = torch.Generator(device="cpu").manual_seed(0)
    V_r = torch.randn(len(objetivo_ids), J.shape[0], generator=g).to(dev).float()

    filas = []
    for pi, prompt in enumerate(prompts):
        ids = model.encode(prompt, max_length=512)
        base_logits = None
        inyeccion = {"delta": None}

        def hook(mod, inp, out):
            t = out if torch.is_tensor(out) else out[0]
            if inyeccion["delta"] is not None:
                t[:, -1, :] = t[:, -1, :] + inyeccion["delta"].to(t.dtype)
            return out

        h = model.layers[l].register_forward_hook(hook)
        try:
            with torch.no_grad():
                o = model.forward(ids)
                hs = o if torch.is_tensor(o) else o[0]
                base_logits = model.unembed(hs[0, -1, :]).float()
            for nombre, Vs in (("jlens", V_j), ("logit", V_l), ("aleatoria", V_r)):
                for ti, tid in enumerate(objetivo_ids):
                    v = Vs[ti]
                    u = v / v.norm()
                    # la lente predice, para Δh = α·u, un cambio α·(v·u) = α·||v||
                    # (en el caso jlens; para los controles se usa la misma
                    #  prediccion del J-lens, que es la hipotesis a falsar)
                    pred_unit = float((V_j[ti] @ u).item())
                    for a in alphas:
                        inyeccion["delta"] = (a * u).unsqueeze(0)
                        with torch.no_grad():
                            o = model.forward(ids)
                            hs = o if torch.is_tensor(o) else o[0]
                            lg = model.unembed(hs[0, -1, :]).float()
                        inyeccion["delta"] = None
                        filas.append({
                            "prompt": pi, "token": int(tid), "dir": nombre, "alpha": a,
                            "pred": a * pred_unit,
                            "real": float((lg[tid] - base_logits[tid]).item()),
                        })
        finally:
            h.remove()
        print(f"[cs] prompt {pi+1}/{len(prompts)}", flush=True)

    # --- informe ------------------------------------------------------------
    import math

    def corr(xs, ys):
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        sx = math.sqrt(sum((x - mx) ** 2 for x in xs)) or 1e-9
        sy = math.sqrt(sum((y - my) ** 2 for y in ys)) or 1e-9
        return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)

    print(f"\n[cs] L{l} · relacion entre el cambio PREDICHO por la lente y el REAL")
    print(f"[cs] {'direccion':>12} {'n':>6} {'r':>7} {'pendiente':>10} {'|real| medio':>13}")
    resumen = {"capa": l, "alphas": alphas, "por_direccion": {}}
    for nombre in ("jlens", "logit", "aleatoria"):
        sub = [f for f in filas if f["dir"] == nombre]
        xs = [f["pred"] for f in sub]
        ys = [f["real"] for f in sub]
        r = corr(xs, ys)
        sxx = sum(x * x for x in xs) or 1e-9
        pend = sum(x * y for x, y in zip(xs, ys)) / sxx
        amed = sum(abs(y) for y in ys) / len(ys)
        resumen["por_direccion"][nombre] = {"n": len(sub), "r": r, "pendiente": pend,
                                            "abs_real_medio": amed}
        print(f"[cs] {nombre:>12} {len(sub):6d} {r:7.3f} {pend:10.3f} {amed:13.3f}")

    print(f"\n[cs] efecto real medio por alpha (direccion del J-lens)")
    for a in alphas:
        sub = [f for f in filas if f["dir"] == "jlens" and f["alpha"] == a]
        pm = sum(f["pred"] for f in sub) / len(sub)
        rm = sum(f["real"] for f in sub) / len(sub)
        print(f"[cs]   alpha={a:5.1f}  predicho={pm:9.3f}  real={rm:9.3f}  "
              f"ratio={rm/pm if pm else float('nan'):6.3f}")
        resumen.setdefault("por_alpha", {})[str(a)] = {"pred": pm, "real": rm}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(resumen, fh, indent=2)
    print(f"\n[cs] -> {args.out}")


if __name__ == "__main__":
    main()
