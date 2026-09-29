#!/usr/bin/env python3
"""
inspect_layers.py
=================
Lee SOLO el config (no carga pesos) y dice que capas va a entrenar
--train_top_frac.

No asume el nombre del campo: arquitecturas nuevas (Qwen3.5) o hibridas usan
'num_layers', 'layer_types', o esconden el conteo en un sub-config anidado
('text_config', etc). Este script los busca todos y, si no encuentra nada, te
muestra el config para no dejarte a ciegas.

Uso:
  python tools/inspect_layers.py --model_path Qwen/Qwen3.5-9B --train_top_frac 0.2
  python tools/inspect_layers.py --model_path Qwen/Qwen3.5-9B --dump
"""

import argparse
from collections import Counter

from transformers import AutoConfig

CANDIDATES = (
    "num_hidden_layers",
    "num_layers",
    "n_layer",
    "n_layers",
    "num_blocks",
    "depth",
)

NESTED = ("text_config", "llm_config", "language_model", "decoder", "transformer")


def as_dict(cfg):
    if hasattr(cfg, "to_dict"):
        return cfg.to_dict()
    if isinstance(cfg, dict):
        return cfg
    return vars(cfg)


def find_n_layers(cfg):
    """Devuelve (n, 'de donde salio') o (None, None)."""
    d = as_dict(cfg)

    for k in CANDIDATES:
        v = d.get(k)
        if isinstance(v, int) and v > 0:
            return v, f"config.{k}"

    for k in ("layer_types", "layer_pattern", "block_types"):
        v = d.get(k)
        if isinstance(v, (list, tuple)) and len(v) > 0:
            return len(v), f"len(config.{k})"

    for nk in NESTED:
        sub = d.get(nk)
        if isinstance(sub, dict):
            for k in CANDIDATES:
                v = sub.get(k)
                if isinstance(v, int) and v > 0:
                    return v, f"config.{nk}.{k}"
            for k in ("layer_types", "layer_pattern"):
                v = sub.get(k)
                if isinstance(v, (list, tuple)) and len(v) > 0:
                    return len(v), f"len(config.{nk}.{k})"

    for k, v in sorted(d.items()):
        if "layer" in k.lower() and isinstance(v, int) and 4 <= v <= 512:
            return v, f"config.{k} (heuristica)"

    return None, None


def get(cfg, *names, default=None):
    d = as_dict(cfg)
    for n in names:
        if d.get(n) is not None:
            return d[n]
    for n in names:
        for nk in NESTED:
            sub = d.get(nk)
            if isinstance(sub, dict) and sub.get(n) is not None:
                return sub[n]
    return default


def dump(cfg):
    d = as_dict(cfg)
    print("-" * 64)
    print("  CONFIG COMPLETO")
    print("-" * 64)
    for k, v in sorted(d.items()):
        if isinstance(v, dict):
            print(f"  {k:32s} dict(keys={sorted(v)[:8]})")
        elif isinstance(v, (list, tuple)):
            print(f"  {k:32s} list(len={len(v)})  ej={str(v[:3])[:40]}")
        else:
            print(f"  {k:32s} {str(v)[:56]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--train_top_frac", type=float, default=0.2)
    ap.add_argument("--dump", action="store_true", help="imprimir el config completo")
    a = ap.parse_args()

    c = AutoConfig.from_pretrained(a.model_path, trust_remote_code=True)

    n, src = find_n_layers(c)
    tied = bool(get(c, "tie_word_embeddings", default=False))
    n_exp = get(c, "num_experts", "n_routed_experts")

    print("=" * 64)
    print(f"  modelo              : {a.model_path}")
    print(f"  clase de config     : {type(c).__name__}")
    print(f"  model_type          : {get(c, 'model_type', default='?')}")
    print(f"  hidden_size         : {get(c, 'hidden_size', 'd_model', default='?')}")
    print(f"  vocab_size          : {get(c, 'vocab_size', default='?')}")
    print(f"  tie_word_embeddings : {tied}")
    if n_exp:
        print(f"  MoE                 : {n_exp} expertos, "
              f"{get(c, 'num_experts_per_tok', default='?')} activos/token")

    if n is None:
        print("=" * 64)
        print("  NO pude determinar el numero de capas desde el config.")
        print("  Abajo va el config para identificar el campo correcto.")
        dump(c)
        print("=" * 64)
        print("  Esto NO bloquea el entrenamiento: freeze_bottom() cuenta las")
        print("  capas con len() sobre el modulo real, no desde el config.")
        print("  Corre el smoke y lee el numero que imprime.")
        print("=" * 64)
        return

    k = max(1, int(round(a.train_top_frac * n)))
    first = n - k

    print(f"  num de capas        : {n}   (leido de {src})")
    print("-" * 64)
    print(f"  train_top_frac={a.train_top_frac}  ->  {k} de {n} capas ({k/n:.1%})")
    print(f"  capas ENTRENABLES   : {first} .. {n - 1}")
    print(f"  capas CONGELADAS    : 0 .. {first - 1}")
    print(f"  norm final          : entrenable")
    print(f"  lm_head             : {'OMITIDO (tied)' if tied else 'entrenable'}")

    lt = get(c, "layer_types", "layer_pattern")
    if isinstance(lt, (list, tuple)) and len(lt) == n:
        print("-" * 64)
        print("  ARQUITECTURA HIBRIDA (layer_types presente)")
        print(f"  tipos en todo el modelo : {dict(Counter(lt))}")
        print(f"  tipos en el bloque top  : {dict(Counter(lt[first:]))}")
        print("  OJO: si la mezcla del bloque superior difiere del resto, el")
        print("       congelamiento cambia QUE MECANISMO entrenas, no solo cuanto.")
        print("       Vale mencionarlo en el paper.")

    if n_exp:
        print("-" * 64)
        print("  modelo MoE: la estimacion de params no aplica.")
        print("  Lee el numero real que imprime freeze_bottom() en el smoke.")
        print("=" * 64)
        if a.dump:
            dump(c)
        return

    try:
        h = int(get(c, "hidden_size", "d_model"))
        nh = int(get(c, "num_attention_heads"))
        nkv = int(get(c, "num_key_value_heads", default=nh) or nh)
        hd = int(get(c, "head_dim", default=0) or (h // nh))
        inter = int(get(c, "intermediate_size", "ffn_hidden_size"))
        vocab = int(get(c, "vocab_size"))

        per = (h * nh * hd) + 2 * (h * nkv * hd) + (nh * hd * h) + 3 * h * inter + 2 * h
        emb = vocab * h
        head = 0 if tied else vocab * h
        total = emb + n * per + h + head
        trainable = k * per + h + head

        print("-" * 64)
        print(f"  params totales  (aprox) : {total/1e9:.2f}B")
        print(f"  params entrenables      : {trainable/1e9:.2f}B ({trainable/total:.1%})")
        print(f"  estados Adam fp32 (m+v) : {trainable*8/1e9:.1f}GB total "
              f"-> {trainable*8/1e9/8:.1f}GB por GPU (8 GPUs sharded)")
        print("  (aproximacion densa; ignora biases y detalles arquitectonicos)")
    except Exception as e:
        print("-" * 64)
        print(f"  (no pude estimar params: {e})")

    print("=" * 64)
    if a.dump:
        dump(c)


if __name__ == "__main__":
    main()
