#!/usr/bin/env python3
"""Corta secuencias en el primer EOS (arregla el bucle de qwen_v1). DRY-RUN por defecto."""
import argparse, glob, gzip, os, pickle
from collections import Counter
import numpy as np


def first_eos(ids, eos_id):
    ids = np.asarray(ids).tolist()
    return ids.index(eos_id) + 1 if eos_id in ids else None


def _atomic_write(path, obj):
    tmp = path + ".tmp"
    with gzip.open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def process_pkl(path, eos_id, apply):
    with gzip.open(path, "rb") as f:
        d = pickle.load(f)
    if d.get("truncated_at_eos"):
        return "ya_truncado", 0, 0
    ids = d.get("gen_ids")
    if ids is None:
        return "sin_gen_ids", 0, 0
    n = len(np.asarray(ids).tolist())
    cut = first_eos(ids, eos_id)
    if cut is None:
        return "sin_eos", n, 0
    removed = n - cut
    if removed == 0:
        if apply:
            d["truncated_at_eos"] = True
            d["orig_gen_len"] = n
            _atomic_write(path, d)
        return "ya_limpio", n, 0
    if not apply:
        return "cortaria", n, removed
    for k, v in list(d.items()):
        if v is None:
            continue
        try:
            L = len(v)
        except TypeError:
            continue
        if L == n and k != "prompt":
            if isinstance(v, np.ndarray):
                d[k] = v[:cut]
            elif isinstance(v, (list, tuple)):
                d[k] = type(v)(list(v)[:cut])
    for k, v in list(d.items()):
        if isinstance(v, np.ndarray) and v.ndim >= 2:
            ax = [i for i, s in enumerate(v.shape) if s == n]
            if len(ax) == 1:
                sl = [slice(None)] * v.ndim
                sl[ax[0]] = slice(0, cut)
                d[k] = v[tuple(sl)]
    d["gen_len"] = cut
    d["orig_gen_len"] = n
    d["truncated_at_eos"] = True
    secs = d.get("sections")
    meta = d.get("section_meta")
    if secs is not None and isinstance(meta, dict):
        secs = list(secs)
        meta["n_thinking"] = sum(s == "thinking" for s in secs)
        meta["n_final"] = sum(s == "final_response" for s in secs)
        meta["n_preamble"] = sum(s == "preamble" for s in secs)
    _atomic_write(path, d)
    return "cortado", n, removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--eos_id", type=int, default=248046)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    pkls = sorted(glob.glob(os.path.join(args.model_dir, "*", "*_gen.pkl.gz")))
    print(f"{'APLICANDO' if args.apply else 'DRY-RUN'} sobre {len(pkls)} pkls en {args.model_dir} (EOS={args.eos_id})")
    status = Counter(); removed_list = []
    for p in pkls:
        st, n, rem = process_pkl(p, args.eos_id, args.apply)
        status[st] += 1
        if rem:
            removed_list.append(rem)
    print("\nresumen:")
    for k, v in status.most_common():
        print(f"  {k}: {v}")
    if removed_list:
        r = np.array(removed_list)
        print(f"\ntokens de bucle {'eliminados' if args.apply else 'que se eliminarian'}: "
              f"mediana={int(np.median(r))} media={r.mean():.0f} max={r.max()}")
    if not args.apply:
        print("\n(DRY-RUN: no se escribio nada. Repite con --apply para aplicar.)")


if __name__ == "__main__":
    main()
