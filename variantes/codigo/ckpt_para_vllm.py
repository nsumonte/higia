#!/usr/bin/env python3
"""
ckpt_para_vllm.py — hace cargable en vLLM un checkpoint del trainer.
====================================================================
EL PROBLEMA
El trainer guarda con `language_model_only`: 427 tensores con prefijo `model.*`
y un config.json SIN campo `architectures`. vLLM infiere `Qwen3_5TextModel` y
aborta:

    Model architectures ['Qwen3_5TextModel'] are not supported for now

El repo del Hub, en cambio, es multimodal: `Qwen3_5ForConditionalGeneration`,
775 tensores con prefijo `model.language_model.*` mas la torre visual
`model.visual.*` y la cabeza `mtp.*`. Es el mismo desajuste de nombres que ya
aparecio al fusionar checkpoints.

LA CONVERSION
Se construye un directorio con la estructura del repo base y los pesos del
modelo de lenguaje sustituidos por los del checkpoint:

    config.json                 <- del BASE (multimodal, con architectures)
    model.language_model.X      <- del CHECKPOINT (model.X), 427 tensores
    lm_head.weight              <- del CHECKPOINT
    model.visual.* / mtp.*      <- del BASE, intactos
    tokenizer / chat_template   <- del CHECKPOINT
    generation_config.json      <- del CHECKPOINT (trae el [FIX EOS])

La torre visual se conserva aunque no se use (`language_model_only=True` en
vLLM): asi el directorio es un modelo completo y coherente, y no depende de que
el cargador tolere pesos ausentes.

NO es un merge: el 100% del modelo de lenguaje sale del checkpoint. Los pesos
que vienen del base son EXACTAMENTE los modulos que el SFT nunca tocó.

VERIFICACION OBLIGATORIA
El script comprueba que los 427 tensores del checkpoint encuentran su hueco en
el base con shape identico, y aborta si falta uno. Aun asi, tras convertir hay
que reproducir un numero conocido con el arnes: la conversion es mecanica pero
un error aqui da un modelo silenciosamente distinto.

Uso:
  python3 tools/ckpt_para_vllm.py --ckpt <.../tfmr> --salida <dir> [--dry_run]
"""
import argparse
import glob
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PRE_HUB = "model.language_model."
PRE_CKPT = "model."


def indexa(d):
    idx = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(f, framework="pt") as h:
            for k in h.keys():
                idx[k] = f
    if not idx:
        raise SystemExit(f"✗ no hay *.safetensors en {d}")
    return idx


def lee(idx, k, cache):
    f = idx[k]
    if f not in cache:
        cache[f] = safe_open(f, framework="pt")
    return cache[f].get_tensor(k)


def a_clave_hub(k):
    """clave del checkpoint -> clave del repo multimodal"""
    if k == "lm_head.weight":
        return k
    if k.startswith(PRE_CKPT):
        return PRE_HUB + k[len(PRE_CKPT):]
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="el tfmr/ del checkpoint")
    ap.add_argument("--base", default=None,
                    help="repo base; por defecto el snapshot de Qwen3.5-9B en HF_HOME")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    base = args.base or (glob.glob(
        "/data/hf_cache/hub/models--Qwen--Qwen3.5-9B/snapshots/*/") or [None])[0]
    if not base or not os.path.isdir(base):
        raise SystemExit("✗ no encuentro el repo base; pasalo con --base")
    if not os.path.isdir(args.ckpt):
        raise SystemExit(f"✗ no existe {args.ckpt}")
    if os.path.exists(args.salida) and not args.force and not args.dry_run:
        raise SystemExit(f"✗ {args.salida} ya existe. Usa --force.")

    ib, ic = indexa(base), indexa(args.ckpt)
    print(f"  base      {len(ib)} tensores   {base}")
    print(f"  checkpoint {len(ic)} tensores   {args.ckpt}")

    cb, cc = {}, {}
    # verificacion ANTES de escribir 20 GB
    faltan, malshape = [], []
    for k in ic:
        kh = a_clave_hub(k)
        if kh not in ib:
            faltan.append(k)
            continue
        sc = lee(ic, k, cc).shape
        sb = lee(ib, kh, cb).shape
        if tuple(sc) != tuple(sb):
            malshape.append((k, tuple(sc), tuple(sb)))
    if faltan or malshape:
        raise SystemExit(
            f"✗ conversion imposible: {len(faltan)} claves sin hueco en el base "
            f"(ej {faltan[:3]}), {len(malshape)} con shape distinto "
            f"(ej {malshape[:2]}). Aborto sin escribir nada.")
    print(f"  ✓ los {len(ic)} tensores del checkpoint encajan en el base")
    sustituidos = {a_clave_hub(k) for k in ic}
    print(f"  ✓ del base se conservan {len(ib)-len(sustituidos)} tensores "
          "(torre visual + mtp, que el SFT nunca toco)")

    if args.dry_run:
        print("\n(DRY-RUN: verificado, nada escrito)")
        return

    os.makedirs(args.salida, exist_ok=True)
    fuera = {}
    for i, kh in enumerate(sorted(ib)):
        if kh in sustituidos:
            kc = next(k for k in ic if a_clave_hub(k) == kh)
            t = lee(ic, kc, cc)
        else:
            t = lee(ib, kh, cb)
        fuera[kh] = t.to(torch.bfloat16).contiguous()
        if i % 200 == 0:
            print(f"    {i}/{len(ib)} tensores", flush=True)
    save_file(fuera, os.path.join(args.salida, "model.safetensors"),
              metadata={"format": "pt"})

    shutil.copy2(os.path.join(base, "config.json"),
                 os.path.join(args.salida, "config.json"))
    copiados = ["config.json (del BASE)"]
    for f in ["generation_config.json", "tokenizer.json", "tokenizer_config.json",
              "chat_template.jinja", "vocab.json", "merges.txt",
              "special_tokens_map.json", "preprocessor_config.json"]:
        o = os.path.join(args.ckpt, f)
        if os.path.isfile(o):
            shutil.copy2(o, os.path.join(args.salida, f))
            copiados.append(f)
        elif os.path.isfile(os.path.join(base, f)):
            shutil.copy2(os.path.join(base, f), os.path.join(args.salida, f))
            copiados.append(f + " (del base)")
    with open(os.path.join(args.salida, "conversion.json"), "w") as fh:
        json.dump({"ckpt": args.ckpt, "base": base,
                   "tensores_del_ckpt": len(ic),
                   "tensores_del_base": len(ib) - len(sustituidos)}, fh, indent=2)
    print(f"\n✓ {args.salida}  ({len(fuera)} tensores)")
    print(f"  copiados: {', '.join(copiados)}")
    print("  AHORA: reproducir un numero conocido con el arnes antes de usarlo.")


if __name__ == "__main__":
    main()
