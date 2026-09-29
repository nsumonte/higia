#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fase 0 — spike de viabilidad del Jacobian lens (J-lens) sobre Qwen3.5-9B.

Qwen3.5-9B no es un decoder denso clásico: es **híbrido** (24 capas
`linear_attention` tipo Gated DeltaNet + 8 de `full_attention`, con
`full_attention_interval=4`) y viene envuelto en `Qwen3_5ForConditionalGeneration`
(multimodal). El estimador de `jlens` necesita un forward con `retain_graph` y
`ceil(d_model/dim_batch)` backwards sucesivos contra el mismo grafo, así que hay
tres cosas que pueden matar el proyecto antes de gastar horas de GPU:

  E1  el layout multimodal no se detecta / el forward text-only falla (mrope)
  E2  el gradiente no atraviesa las capas de atención lineal
  E3  el kernel de Gated DeltaNet libera su estado tras el primer backward
      y `retain_graph=True` no sobrevive N backwards

Este script comprueba E1–E3, mide el costo real de un backward para extrapolar
el fiteo completo, y hace un mini-fit + lectura para ver que el readout no es
ruido. Uso:

    cd ~/higia && source ~/higia-uq/.venv/bin/activate
    export HF_HOME=/data/hf_cache
    python shared/jlens/phase0_smoke.py --stage all

Salidas y artefactos van a `--out-dir` (por defecto en /data, nunca en /).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time

import torch

MODELO_POR_DEFECTO = "Qwen/Qwen3.5-9B"

# Prompts de texto corrido para el mini-fit. Necesitan > skip_first+1 tokens
# (17 por defecto); apuntamos a ~80-128 tokens cada uno. Mezcla es/en porque
# una de las preguntas abiertas es cuánto depende la lente del idioma.
PROMPTS_FIT = [
    "La insuficiencia cardiaca con fraccion de eyeccion reducida se define por una "
    "fraccion de eyeccion del ventriculo izquierdo menor o igual al cuarenta por ciento. "
    "El tratamiento de base combina un inhibidor del sistema renina angiotensina, un "
    "betabloqueador, un antagonista del receptor de mineralocorticoides y un inhibidor "
    "del cotransportador de sodio y glucosa tipo dos. La titulacion de dosis debe ser "
    "progresiva y vigilando la funcion renal y el potasio serico del paciente.",
    "El diagnostico de diabetes mellitus tipo dos se establece con una glicemia de ayuno "
    "mayor o igual a ciento veintiseis miligramos por decilitro en dos determinaciones, "
    "una hemoglobina glicosilada mayor o igual a seis coma cinco por ciento, o una "
    "glicemia mayor o igual a doscientos miligramos por decilitro a las dos horas de una "
    "carga oral de setenta y cinco gramos de glucosa. En pacientes sintomaticos con "
    "hiperglicemia franca una sola determinacion alterada es suficiente.",
    "La neumonia adquirida en la comunidad se clasifica segun gravedad con la escala CURB "
    "sesenta y cinco, que considera confusion, urea elevada, frecuencia respiratoria mayor "
    "o igual a treinta por minuto, presion arterial baja y edad mayor o igual a sesenta y "
    "cinco anos. Los pacientes con puntaje cero o uno pueden manejarse de forma ambulatoria "
    "mientras que un puntaje de tres o mas obliga a considerar el ingreso a una unidad de "
    "cuidados intensivos para monitorizacion continua.",
    "The capital of France is Paris, a city on the river Seine that has served as the "
    "political and cultural center of the country for centuries. France uses the euro as "
    "its currency, having replaced the franc in two thousand and two. Its neighbours "
    "include Spain to the south, Italy and Switzerland to the east, and Belgium and "
    "Germany to the north. The official language is French, which is also spoken across "
    "large parts of west and central Africa as a legacy of the colonial period.",
]

# Prompts de lectura: hechos de una sola ficha para que el top-1 del lens sea
# interpretable, en el estilo del walkthrough upstream.
PROMPTS_LECTURA = [
    "Fact: The currency used in the country shaped like a boot is",
    "Dato: la capital de Francia es la ciudad de",
    "Dato: el organo que produce la insulina es el",
]


def log_seccion(titulo: str) -> None:
    print(f"\n{'=' * 78}\n{titulo}\n{'=' * 78}", flush=True)


def cargar_modelo(model_path: str, device: str, dtype: torch.dtype):
    """Carga el modelo HF + tokenizer. Qwen3.5 es multimodal, asi que el
    AutoClass de causal LM puede no estar registrado: probamos en orden."""
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(model_path)
    ultimo_error = None
    for nombre_clase in (
        "AutoModelForCausalLM",
        "AutoModelForImageTextToText",
        "AutoModel",
    ):
        clase = getattr(transformers, nombre_clase, None)
        if clase is None:
            continue
        try:
            hf = clase.from_pretrained(model_path, dtype=dtype)
            print(f"[carga] {nombre_clase} -> {type(hf).__name__}")
            return hf.to(device), tok
        except Exception as exc:  # noqa: BLE001
            ultimo_error = exc
            print(f"[carga] {nombre_clase} fallo: {type(exc).__name__}: {exc}")
    raise RuntimeError(f"no se pudo cargar {model_path}: {ultimo_error}")


def stage1_layout(hf, tok):
    """E1a — deteccion de layout multimodal y coherencia con el config."""
    import jlens

    log_seccion("STAGE 1 — layout / from_hf")
    model = jlens.from_hf(hf, tok)
    print(f"[layout] {model.layout}")
    print(f"[layout] {model!r}")
    tcfg = hf.config.get_text_config()
    tipos = getattr(tcfg, "layer_types", None)
    if tipos:
        lineales = [i for i, t in enumerate(tipos) if t == "linear_attention"]
        plenas = [i for i, t in enumerate(tipos) if t == "full_attention"]
        print(f"[arch] linear_attention: {len(lineales)} capas -> {lineales}")
        print(f"[arch] full_attention  : {len(plenas)} capas -> {plenas}")
    print(f"[arch] bloque[0] = {type(model.layers[0]).__name__}")
    print(f"[arch] attn_impl = {getattr(hf.config, '_attn_implementation', '?')}")
    print(f"[tok]  bos_token_id={tok.bos_token_id} eos_token_id={tok.eos_token_id}")
    return model


def stage2_forward(model):
    """E1b — forward text-only por el text_module (mrope sin imagenes)."""
    log_seccion("STAGE 2 — forward text-only")
    ids = model.encode(PROMPTS_FIT[0], max_length=128)
    print(f"[fwd] input_ids {tuple(ids.shape)}")
    with torch.no_grad():
        out = model.forward(ids)
    h = out if torch.is_tensor(out) else out[0]
    print(f"[fwd] hidden {tuple(h.shape)} dtype={h.dtype} finito={torch.isfinite(h).all().item()}")
    with torch.no_grad():
        logits = model.unembed(h[:, -1, :])
    top = logits[0].float().topk(5)
    print(f"[fwd] logits {tuple(logits.shape)}")
    print("[fwd] top-5 siguiente token:")
    for val, idx in zip(top.values.tolist(), top.indices.tolist()):
        print(f"         {val:8.3f}  {idx:>7}  {model.tokenizer.decode([idx])!r}")
    return h.shape[1]


def stage3_grad(model, source_layers, target_layer, dim_batch, n_passes_probe):
    """E2 + E3 — el gradiente atraviesa Gated DeltaNet y retain_graph sobrevive
    N backwards. Ademas cronometra los backwards para extrapolar el fiteo."""
    import jlens
    from jlens.fitting import valid_position_mask

    log_seccion("STAGE 3 — gradiente por atencion lineal + retain_graph + timing")
    ids = model.encode(PROMPTS_FIT[0], max_length=128)
    seq_len = ids.shape[1]
    mask = valid_position_mask(seq_len)
    pos = mask.nonzero(as_tuple=True)[0]
    print(f"[grad] seq_len={seq_len} n_valid={len(pos)} source={source_layers} target={target_layer}")

    resultados = {}
    with (
        jlens.ActivationRecorder(
            model.layers,
            at=[*source_layers, target_layer],
            start_graph_at=min(source_layers),
        ) as rec,
        torch.enable_grad(),
    ):
        t0 = time.perf_counter()
        model.forward(ids.expand(dim_batch, -1))
        torch.cuda.synchronize()
        t_fwd = time.perf_counter() - t0
        tgt = rec.activations[target_layer]
        srcs = [rec.activations[l] for l in source_layers]
        print(f"[grad] forward(batch={dim_batch}) {t_fwd:.2f}s  target {tuple(tgt.shape)}")
        for l, a in zip(source_layers, srcs):
            print(f"[grad] L{l:02d} requires_grad={a.requires_grad} is_leaf={a.is_leaf}")

        pos_dev = pos.to(tgt.device)
        b_idx = torch.arange(dim_batch, device=tgt.device)
        cot = torch.zeros_like(tgt)

        tiempos, primer_grad = [], None
        for p in range(n_passes_probe):
            dim_start = p * dim_batch
            cot.zero_()
            cot[b_idx[:, None], pos_dev[None, :], dim_start + b_idx[:, None]] = 1.0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            grads = torch.autograd.grad(
                outputs=tgt, inputs=srcs, grad_outputs=cot, retain_graph=True
            )
            torch.cuda.synchronize()
            tiempos.append(time.perf_counter() - t0)
            g0 = grads[0]
            if p == 0:
                primer_grad = g0.detach().clone()
                # E2: el gradiente debe ser finito y no identicamente cero.
                assert torch.isfinite(g0).all(), "gradiente con NaN/Inf"
                assert g0.abs().sum().item() > 0, "gradiente identicamente cero"
                resultados["grad_norm_L%d" % source_layers[0]] = g0.float().norm().item()
                print(
                    f"[grad] pass 0: ||g||={g0.float().norm().item():.4e} "
                    f"finito=True  no-cero=True  ({tiempos[0]:.2f}s)"
                )
            del grads

        # E3: repetir el pass 0 al final debe dar exactamente lo mismo si el
        # grafo se conservo intacto (modelo en eval, sin dropout).
        cot.zero_()
        cot[b_idx[:, None], pos_dev[None, :], b_idx[:, None]] = 1.0
        g_rep = torch.autograd.grad(
            outputs=tgt, inputs=srcs, grad_outputs=cot, retain_graph=False
        )[0]
        max_dif = (g_rep.float() - primer_grad.float()).abs().max().item()
        print(f"[grad] repeticion del pass 0 tras {n_passes_probe} backwards: max|dif|={max_dif:.3e}")
        assert max_dif == 0.0, f"grafo no deterministico tras retain_graph (max|dif|={max_dif})"

    t_medio = sum(tiempos[1:]) / max(len(tiempos) - 1, 1) if len(tiempos) > 1 else tiempos[0]
    n_total = math.ceil(model.d_model / dim_batch)
    prof_probe = target_layer - min(source_layers) + 1
    print(f"[time] backward medio (excl. el 1o): {t_medio:.3f}s  sobre {prof_probe} bloques")
    print(f"[time] passes para d_model={model.d_model} con dim_batch={dim_batch}: {n_total}")
    est_probe = t_fwd + t_medio * n_total
    est_full = t_fwd + t_medio * n_total * (model.n_layers / prof_probe)
    print(f"[time] ESTIMADO 1 prompt, {prof_probe} bloques : {est_probe / 60:.1f} min")
    print(f"[time] ESTIMADO 1 prompt, profundidad completa: {est_full / 60:.1f} min")
    print(f"[time] ESTIMADO 100 prompts / 8 GPUs (full)   : {est_full * 100 / 8 / 3600:.2f} h")
    resultados.update(
        t_forward=t_fwd,
        t_backward_medio=t_medio,
        n_passes=n_total,
        bloques_probe=prof_probe,
        est_1prompt_probe_min=est_probe / 60,
        est_1prompt_full_min=est_full / 60,
        est_100prompts_8gpu_h=est_full * 100 / 8 / 3600,
        max_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
    )
    print(f"[mem]  pico asignado: {resultados['max_mem_gb']:.1f} GB")
    return resultados


def stage4_minifit(model, source_layers, target_layer, dim_batch, out_dir, n_prompts):
    """Mini-fit real por el camino de `jlens.fit` + lectura J-lens vs logit lens."""
    import jlens

    log_seccion("STAGE 4 — mini-fit + lectura (J-lens vs logit lens)")
    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(out_dir, "phase0_ckpt.pt")
    t0 = time.perf_counter()
    lens = jlens.fit(
        model,
        PROMPTS_FIT[:n_prompts],
        source_layers=source_layers,
        target_layer=target_layer,
        dim_batch=dim_batch,
        max_seq_len=128,
        checkpoint_path=ckpt,
        checkpoint_every=1,
        resume=True,
    )
    dt = time.perf_counter() - t0
    ruta = os.path.join(out_dir, "phase0_lens.pt")
    lens.save(ruta)
    tam = os.path.getsize(ruta) / 1e6
    print(f"[fit]  {n_prompts} prompts en {dt / 60:.1f} min -> {ruta} ({tam:.0f} MB, fp16)")
    print(f"[fit]  {lens!r}")

    for layer in source_layers:
        J = lens.jacobians[layer].float()
        d = J.shape[0]
        diag = J.diagonal().mean().item()
        off = (J.sum() - J.diagonal().sum()).item() / (d * d - d)
        print(
            f"[fit]  L{layer:02d}: ||J||/sqrt(d)={J.norm().item() / math.sqrt(d):.3f} "
            f"diag_media={diag:.4f} offdiag_media={off:.2e}"
        )

    for prompt in PROMPTS_LECTURA:
        print(f"\n[read] {prompt!r}")
        for use_j in (True, False):
            lens_logits, model_logits, _ = lens.apply(
                model, prompt, layers=source_layers, positions=[-1], use_jacobian=use_j
            )
            etiqueta = "J-lens " if use_j else "logit  "
            for layer in source_layers:
                top = lens_logits[layer][0].float().topk(5)
                toks = " | ".join(
                    f"{model.tokenizer.decode([i]).strip()!r}"
                    for i in top.indices.tolist()
                )
                print(f"       {etiqueta} L{layer:02d}: {toks}")
        top_m = model_logits[0].float().topk(5)
        toks_m = " | ".join(
            f"{model.tokenizer.decode([i]).strip()!r}" for i in top_m.indices.tolist()
        )
        print(f"       modelo   L{model.n_layers - 1:02d}: {toks_m}")
    return {"fit_min": dt / 60, "lens_mb": tam, "n_prompts": n_prompts}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_path", default=MODELO_POR_DEFECTO)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--stage", default="all", choices=["1", "2", "3", "4", "all"])
    ap.add_argument("--dim_batch", type=int, default=16)
    ap.add_argument("--source_layers", default="24,28",
                    help="capas fuente del smoke; menos profundidad = smoke mas rapido")
    ap.add_argument("--target_layer", type=int, default=-1)
    ap.add_argument("--probe_passes", type=int, default=6,
                    help="backwards cronometrados en el stage 3")
    ap.add_argument("--fit_prompts", type=int, default=2)
    ap.add_argument("--out_dir", default="/data/jlens/phase0")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    torch.manual_seed(0)

    source_layers = [int(x) for x in args.source_layers.split(",")]

    log_seccion("FASE 0 — J-lens sobre " + args.model_path)
    print(f"[env]  torch={torch.__version__} cuda={torch.version.cuda} device={args.device}")
    import transformers

    from transformers.utils.import_utils import (
        is_causal_conv1d_available,
        is_flash_linear_attention_available,
    )

    print(f"[env]  transformers={transformers.__version__}")
    print(
        f"[env]  causal_conv1d={is_causal_conv1d_available()} "
        f"fla={is_flash_linear_attention_available()} "
        "(ambos False => camino torch puro en Gated DeltaNet, autograd limpio)"
    )
    print(f"[env]  HF_HOME={os.environ.get('HF_HOME')}")

    hf, tok = cargar_modelo(args.model_path, args.device, torch.bfloat16)
    model = stage1_layout(hf, tok)
    target = args.target_layer if args.target_layer >= 0 else model.n_layers + args.target_layer

    resumen = {
        "model_path": args.model_path,
        "source_layers": source_layers,
        "target_layer": target,
        "dim_batch": args.dim_batch,
        "n_layers": model.n_layers,
        "d_model": model.d_model,
        "layout": str(model.layout),
    }
    if args.stage in ("2", "all"):
        resumen["seq_len"] = stage2_forward(model)
    if args.stage in ("3", "all"):
        resumen["timing"] = stage3_grad(
            model, source_layers, target, args.dim_batch, args.probe_passes
        )
    if args.stage in ("4", "all"):
        resumen["minifit"] = stage4_minifit(
            model, source_layers, target, args.dim_batch, args.out_dir, args.fit_prompts
        )

    os.makedirs(args.out_dir, exist_ok=True)
    ruta_resumen = os.path.join(args.out_dir, "phase0_resumen.json")
    with open(ruta_resumen, "w") as fh:
        json.dump(resumen, fh, indent=2, ensure_ascii=False)
    log_seccion("FASE 0 OK — resumen en " + ruta_resumen)


if __name__ == "__main__":
    main()
