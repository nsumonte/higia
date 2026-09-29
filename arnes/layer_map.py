#!/usr/bin/env python3
"""
layer_map.py
============
Para arquitecturas HIBRIDAS (Qwen3.5: atencion lineal + atencion full alternadas)
el corte del 20% redondo puede caer en medio de un bloque repetido, lo que hace
el experimento mas dificil de interpretar: no solo cambias CUANTAS capas
entrenas, sino que mezcla de mecanismos.

Este script imprime el mapa de capas y evalua cortes candidatos: cuantas capas,
que composicion, y si el borde queda alineado con el periodo de la arquitectura.

Tambien desglosa el lm_head, que con vocabularios grandes puede ser la mitad del
presupuesto de parametros entrenables.

Uso:
  python tools/layer_map.py --model_path Qwen/Qwen3.5-9B
  python tools/layer_map.py --model_path Qwen/Qwen3.5-9B --fracs 0.2 0.25 0.3
"""

import argparse
from collections import Counter

NESTED = ("text_config", "llm_config", "language_model", "decoder")


def as_dict(cfg):
    return cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)


def dig(cfg, key, default=None):
    """Busca key en el config y en los sub-configs de texto."""
    d = as_dict(cfg)
    if d.get(key) is not None:
        return d[key]
    for nk in NESTED:
        sub = d.get(nk)
        if isinstance(sub, dict) and sub.get(key) is not None:
            return sub[key]
    return default


def detect_period(layer_types, minority):
    """Periodo de repeticion segun las posiciones del tipo minoritario."""
    pos = [i for i, t in enumerate(layer_types) if t == minority]
    if len(pos) < 2:
        return None, pos
    diffs = {pos[i + 1] - pos[i] for i in range(len(pos) - 1)}
    return (diffs.pop() if len(diffs) == 1 else None), pos


def analyze(layer_types, fracs, per_layer_params=None, head_params=None):
    n = len(layer_types)
    counts = Counter(layer_types)
    minority = min(counts, key=counts.get)
    period, pos = detect_period(layer_types, minority)

    print("=" * 70)
    print(f"  MAPA DE CAPAS  ({n} capas)")
    print("=" * 70)
    for i, t in enumerate(layer_types):
        mark = "  <<<" if t == minority else ""
        print(f"    {i:3d}  {t}{mark}")
    print("-" * 70)
    print(f"  composicion : {dict(counts)}")
    print(f"  posiciones de '{minority}' : {pos}")
    if period:
        print(f"  periodo detectado : cada {period} capas "
              f"-> hay {n // period} bloques completos")
    else:
        print("  periodo : irregular (no hay un patron uniforme)")

    print()
    print("=" * 70
          )
    print("  CORTES CANDIDATOS")
    print("=" * 70)
    hdr = f"  {'frac':>6} {'capas':>6} {'desde':>6}  {'composicion del bloque':<38} {'borde'}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    rows = []
    for f in fracs:
        k = max(1, int(round(f * n)))
        first = n - k
        comp = dict(Counter(layer_types[first:]))
        if period:
            aligned = (first % period == 0)
            borde = "ALINEADO" if aligned else f"corta bloque (first%{period}={first % period})"
        else:
            borde = "-"
        rows.append((f, k, first, comp, borde))
        print(f"  {f:>6.3f} {k:>6d} {first:>6d}  {str(comp):<38} {borde}")

    if per_layer_params and head_params:
        print()
        print("=" * 70)
        print("  PRESUPUESTO DE PARAMETROS ENTRENABLES (aprox)")
        print("=" * 70)
        print(f"  lm_head : {head_params/1e9:.3f}B  <- constante, no depende del corte")
        print(f"  {'frac':>6} {'capas':>6} {'solo capas':>12} {'+ lm_head':>12} "
              f"{'% del total que es head':>24}")
        print("  " + "-" * 66)
        for f, k, first, comp, _ in rows:
            body = k * per_layer_params
            tot = body + head_params
            print(f"  {f:>6.3f} {k:>6d} {body/1e9:>11.3f}B {tot/1e9:>11.3f}B "
                  f"{head_params/tot:>23.0%}")
        print()
        print("  Si el head domina el presupuesto, vale correr un arm con")
        print("  TRAIN_LM_HEAD=0 para separar 'reajuste de la distribucion de")
        print("  salida' de 'reajuste de las capas superiores'.")

    print("=" * 70)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--fracs", type=float, nargs="+",
                    default=[0.125, 0.1875, 0.2, 0.25, 0.3125, 0.375])
    a = ap.parse_args()

    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(a.model_path, trust_remote_code=True)

    lt = dig(c, "layer_types") or dig(c, "layer_pattern")
    n = dig(c, "num_hidden_layers") or dig(c, "num_layers")

    if not lt:
        if not n:
            raise SystemExit("No encontre layer_types ni num_hidden_layers.")
        print(f"El modelo no expone layer_types: arquitectura homogenea de {n} capas.")
        lt = ["layer"] * int(n)

    # estimacion de params (denso estandar; solo orientativa en hibridos)
    per_layer = head = None
    try:
        h = int(dig(c, "hidden_size"))
        nh = int(dig(c, "num_attention_heads"))
        nkv = int(dig(c, "num_key_value_heads", nh) or nh)
        hd = int(dig(c, "head_dim", 0) or (h // nh))
        inter = int(dig(c, "intermediate_size"))
        vocab = int(dig(c, "vocab_size"))
        tied = bool(dig(c, "tie_word_embeddings", False))
        per_layer = (h * nh * hd) + 2 * (h * nkv * hd) + (nh * hd * h) + 3 * h * inter + 2 * h
        head = 0 if tied else vocab * h
        print(f"  vocab={vocab:,}  hidden={h}  -> lm_head = {head/1e9:.3f}B params")
        if len(set(lt)) > 1:
            print("  AVISO: arquitectura hibrida. El costo por capa NO es uniforme")
            print("         (las capas de atencion lineal tienen otra parametrizacion),")
            print("         asi que 'solo capas' abajo es orientativo. El numero real")
            print("         lo imprime freeze_bottom() en el smoke.")
        if dig(c, "vision_config"):
            print("  AVISO: el modelo tiene torre de vision. Queda CONGELADA (bien para")
            print("         SFT de texto), pero infla el denominador de 'params totales'.")
        print()
    except Exception as e:
        print(f"  (sin estimacion de params: {e})\n")

    analyze(lt, a.fracs, per_layer, head)


if __name__ == "__main__":
    main()
