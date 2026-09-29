#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Aisla por que el fiteo escala mal con el numero de capas fuente.

Medido: con 4 capas fuente un pass tarda 0.63 s; con 31 tarda ~3.9 s. Eso son
~0.12 s por capa fuente por pass, que no puede ser trafico de memoria (el
gradiente de una capa son 15 MB). La hipotesis es el `.cpu()` **sincrono** que
`jacobian_for_prompt` hace por capa y por pass: 31 x 256 = 7.936 sincronizaciones
GPU->CPU por prompt.

Variantes cronometradas, todas con la misma matematica:

  A  upstream           por capa: grad -> .float().mean(1) -> .cpu()
  B  transfer agrupada  stack de las 31 filas -> UN solo .cpu() por pass
  C  acumulacion en GPU  se escribe en un buffer [d,d] fp32 en GPU; nada de .cpu()
  D  referencia          4 capas fuente, como el microbenchmark original

Se verifica que B y C dan filas **bit a bit identicas** a A antes de creer
ningun numero.

    python shared/jlens/bench_fitting.py --passes 6
"""

from __future__ import annotations

import argparse
import json
import time

import torch


def preparar(model, prompt: str, source_layers: list[int], target_layer: int,
             dim_batch: int, max_seq_len: int):
    """Forward con grafo retenido; devuelve lo que necesitan los passes."""
    import jlens
    from jlens.fitting import valid_position_mask

    ids = model.encode(prompt, max_length=max_seq_len)
    seq_len = ids.shape[1]
    pos = valid_position_mask(seq_len).nonzero(as_tuple=True)[0]

    rec = jlens.ActivationRecorder(
        model.layers, at=[*source_layers, target_layer], start_graph_at=min(source_layers)
    )
    rec.__enter__()
    torch.enable_grad().__enter__()
    model.forward(ids.expand(dim_batch, -1))
    tgt = rec.activations[target_layer]
    srcs = [rec.activations[l] for l in source_layers]
    return rec, tgt, srcs, pos.to(tgt.device), seq_len


def hacer_cotangente(tgt, pos_dev, dim_batch, dim_start, n_dims):
    b_idx = torch.arange(dim_batch, device=tgt.device)
    cot = torch.zeros_like(tgt)
    cot[b_idx[:n_dims, None], pos_dev[None, :], dim_start + b_idx[:n_dims, None]] = 1.0
    return cot


def correr(variante: str, model, prompt, source_layers, target_layer,
           dim_batch, max_seq_len, n_passes):
    """Cronometra `n_passes` passes de una variante. Devuelve (s_por_pass, filas_pass0)."""
    d_model = model.d_model
    rec, tgt, srcs, pos_dev, _ = preparar(
        model, prompt, source_layers, target_layer, dim_batch, max_seq_len
    )
    if variante == "C":
        buffers = {l: torch.zeros(d_model, d_model, dtype=torch.float32, device=tgt.device)
                   for l in source_layers}
    else:
        buffers = {l: torch.zeros(d_model, d_model, dtype=torch.float32) for l in source_layers}

    tiempos = []
    filas_pass0 = None
    for p in range(n_passes + 1):  # el primero es warmup
        dim_start = p * dim_batch
        n_dims = min(dim_batch, d_model - dim_start)
        cot = hacer_cotangente(tgt, pos_dev, dim_batch, dim_start, n_dims)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        grads = torch.autograd.grad(
            outputs=tgt, inputs=srcs, grad_outputs=cot, retain_graph=True
        )
        if variante in ("A", "D"):
            for l, g in zip(source_layers, grads):
                filas = g[:n_dims, pos_dev, :].float().mean(dim=1)
                buffers[l][dim_start : dim_start + n_dims, :] = filas.cpu()
        elif variante == "B":
            apiladas = torch.stack(
                [g[:n_dims, pos_dev, :].float().mean(dim=1) for g in grads]
            ).cpu()  # UNA sola transferencia por pass
            for i, l in enumerate(source_layers):
                buffers[l][dim_start : dim_start + n_dims, :] = apiladas[i]
        elif variante == "C":
            for l, g in zip(source_layers, grads):
                buffers[l][dim_start : dim_start + n_dims, :] = (
                    g[:n_dims, pos_dev, :].float().mean(dim=1)
                )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if p == 0:
            filas_pass0 = {
                l: buffers[l][:n_dims, :].detach().cpu().clone() for l in source_layers
            }
        else:
            tiempos.append(dt)
        del grads
    rec.__exit__(None, None, None)
    return sum(tiempos) / len(tiempos), filas_pass0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--dim_batch", type=int, default=16)
    ap.add_argument("--max_seq_len", type=int, default=128)
    ap.add_argument("--passes", type=int, default=6)
    ap.add_argument("--out", default="/data/jlens/bench_fitting.json")
    args = ap.parse_args()

    import transformers

    import jlens

    prompt = json_prompt()
    tok = transformers.AutoTokenizer.from_pretrained(args.model_path)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16
    ).to("cuda:0")
    model = jlens.from_hf(hf, tok)
    target = model.n_layers - 1
    todas = list(range(target))          # 31 capas fuente, como la Fase 1
    pocas = [0, 8, 16, 24]               # como el microbenchmark original

    n_passes_totales = model.d_model // args.dim_batch
    resultados = {}
    referencia = None
    for variante, capas in (("A", todas), ("B", todas), ("C", todas), ("D", pocas)):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        s, filas = correr(
            variante, model, prompt, capas, target,
            args.dim_batch, args.max_seq_len, args.passes,
        )
        pico = torch.cuda.max_memory_allocated() / 1e9
        min_prompt = s * n_passes_totales / 60
        resultados[variante] = {
            "capas_fuente": len(capas),
            "s_por_pass": s,
            "min_por_prompt": min_prompt,
            "pico_gb": pico,
        }
        print(
            f"[{variante}] {len(capas):2d} capas  {s:6.3f} s/pass  "
            f"-> {min_prompt:5.1f} min/prompt  pico {pico:.1f} GB",
            flush=True,
        )
        if variante == "A":
            referencia = filas
        elif variante in ("B", "C") and referencia is not None:
            difs = [
                (filas[l].float() - referencia[l].float()).abs().max().item()
                for l in referencia
            ]
            print(f"[{variante}] equivalencia con A: max|dif| = {max(difs):.3e}", flush=True)
            resultados[variante]["max_dif_vs_A"] = max(difs)

    base = resultados["A"]["s_por_pass"]
    for v in ("B", "C"):
        resultados[v]["speedup_vs_A"] = base / resultados[v]["s_por_pass"]
        print(f"[{v}] speedup vs A: {resultados[v]['speedup_vs_A']:.2f}x")

    with open(args.out, "w") as fh:
        json.dump(resultados, fh, indent=2)
    print(f"\n-> {args.out}")


def json_prompt() -> str:
    import json as _json

    with open("/data/jlens/corpus/fit_es_medico_100.json") as fh:
        return _json.load(fh)[0]


if __name__ == "__main__":
    main()
