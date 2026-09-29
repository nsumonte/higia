#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fitea un J-lens sobre un shard del corpus. Un proceso por GPU.

Sigue el idioma de sharding de `eval_accuracy.py` / `score_nll_qwen.py`:
`--shard i/N` y `CUDA_VISIBLE_DEVICES=$g` fijado por el lanzador, de modo que
aqui el device siempre es `cuda:0`. El reparto es **estriado** (`prompts[i::N]`),
no contiguo, para que los shards queden balanceados en largo de prompt.

Cada shard guarda su lente parcial en fp32; `merge_lens.py` las combina con
`JacobianLens.merge()`, que hace la media ponderada por `n_prompts`. La media
del Jacobiano es lineal, asi que fitear por shards y mergear es **exactamente**
equivalente a fitear en un solo proceso.

    CUDA_VISIBLE_DEVICES=3 python shared/jlens/fit_lens.py \
        --corpus /data/jlens/corpus/fit_es_medico_100.json \
        --shard 3/8 --out_dir /data/jlens/qwen35-9b_BASE/es_med
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time

import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--corpus", required=True, help="JSON con una lista de strings")
    ap.add_argument("--shard", required=True, help="formato i/N")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--dim_batch", type=int, default=16,
                    help="16 es el optimo medido en A100-80GB: con 32 el pico es 80 GB "
                         "y el throughput por dimension no mejora")
    ap.add_argument("--target_layer", type=int, default=-1)
    ap.add_argument("--source_layers", default="all",
                    help="'all' = todas las capas bajo target_layer; o lista '0,8,16'")
    ap.add_argument("--max_seq_len", type=int, default=128)
    ap.add_argument("--checkpoint_every", type=int, default=10,
                    help="cada escritura son ~2.1 GB con 31 capas fuente; no bajar a 1")
    ap.add_argument("--no_resume", action="store_true")
    ap.add_argument("--shard_suffix", default="",
                    help="prefijo para los nombres de shard, p.ej. 'ext200_'. Permite fitear "
                         "prompts NUEVOS en el mismo WORK_DIR sin pisar los shards ya hechos: "
                         "merge_lens.py hace glob de lens_shard*.pt y la media ponderada por "
                         "n_prompts da exactamente la lente del corpus ampliado, sin refitear")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Red de seguridad por si se invoca sin run_fit_lens.sh: con 1 proceso por
    # GPU, dejar los hilos de CPU en el default (nproc por proceso) hace el
    # fiteo 4x mas lento por contencion OpenMP. Ver bench_fitting.py.
    n_hilos = int(os.environ.get("TORCH_NUM_THREADS", "1"))
    torch.set_num_threads(n_hilos)

    shard_id, n_shards = (int(x) for x in args.shard.split("/"))
    if not 0 <= shard_id < n_shards:
        raise SystemExit(f"--shard {args.shard} invalido")

    with open(args.corpus) as fh:
        todos = json.load(fh)
    prompts = todos[shard_id::n_shards]  # estriado
    print(
        f"[shard {shard_id}/{n_shards}] {len(prompts)}/{len(todos)} prompts "
        f"de {os.path.basename(args.corpus)}",
        flush=True,
    )

    import transformers

    import jlens

    tok = transformers.AutoTokenizer.from_pretrained(args.model_path)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16
    ).to("cuda:0")
    model = jlens.from_hf(hf, tok)
    print(
        f"[shard {shard_id}] {model!r} layout={model.layout.path} "
        f"torch_threads={torch.get_num_threads()} OMP={os.environ.get('OMP_NUM_THREADS')}",
        flush=True,
    )

    source_layers = (
        None
        if args.source_layers == "all"
        else [int(x) for x in args.source_layers.split(",")]
    )

    os.makedirs(args.out_dir, exist_ok=True)
    sfx = args.shard_suffix
    ckpt = os.path.join(args.out_dir, f"ckpt_shard{sfx}{shard_id}.pt")
    destino = os.path.join(args.out_dir, f"lens_shard{sfx}{shard_id}.pt")

    t0 = time.perf_counter()
    lens = jlens.fit(
        model,
        prompts,
        source_layers=source_layers,
        target_layer=args.target_layer,
        dim_batch=args.dim_batch,
        max_seq_len=args.max_seq_len,
        checkpoint_path=ckpt,
        checkpoint_every=args.checkpoint_every,
        resume=not args.no_resume,
    )
    dt = time.perf_counter() - t0

    # fp32 en los shards: la perdida de precision se pagaria dos veces si
    # guardaramos fp16 antes de mergear. La lente final si va en fp16.
    lens.save(destino, dtype=torch.float32)
    meta = {
        "shard": args.shard,
        "n_prompts": lens.n_prompts,
        "source_layers": lens.source_layers,
        "d_model": lens.d_model,
        "corpus": args.corpus,
        "model_path": args.model_path,
        "dim_batch": args.dim_batch,
        "max_seq_len": args.max_seq_len,
        "minutos": dt / 60,
        "pico_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
    }
    with open(os.path.join(args.out_dir, f"meta_shard{sfx}{shard_id}.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(
        f"[shard {shard_id}] LISTO {lens.n_prompts} prompts en {dt / 60:.1f} min "
        f"-> {destino} (pico {meta['pico_gpu_gb']:.1f} GB)",
        flush=True,
    )
    # El ckpt resumible ya no hace falta y son ~2 GB por shard.
    if os.path.exists(ckpt):
        os.remove(ckpt)
        print(f"[shard {shard_id}] ckpt resumible borrado", flush=True)


if __name__ == "__main__":
    main()
