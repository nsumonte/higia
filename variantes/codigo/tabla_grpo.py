#!/usr/bin/env python3
"""Tabla comparativa de las cuatro corridas: Qwen y Llama, antes y despues de
GRPO, sobre los 11 conjuntos, todas con el MISMO arnes.

Las celdas que faltan se imprimen como `--`, nunca se rellenan con cifras de
otra corrida: mezclar arneses es lo que hizo que `CareQA 0/6693` pareciera
limpio durante meses (BITACORA §GRPO-1.1).
"""
import json, math, os, sys

RAIZ = "/home/nvidia/eunacom_variantes/eval_out/grpo"
# etiqueta -> (directorio, prefijo del fichero, mapa de nombres alternativos)
CORRIDAS = [
    ("Qwen init",  f"{RAIZ}/qwen_init",        "init",  {}),
    ("Qwen GRPO",  f"{RAIZ}/grpo_control_r1c", "final",
     {"original": "preguntas", "shuffle": "preguntas_shuffle",
      "paraphrase": "preguntas_paraphrase", "noto": "preguntas_noto",
      "noto_distractor": "preguntas_noto_distractor",
      "counterfactual": "preguntas_counterfactual"}),
    ("Llama init", f"{RAIZ}/llama_init",       "init",  {}),
    ("Llama GRPO", f"{RAIZ}/llama_final",      "final", {}),
]
CONJ = ["original", "shuffle", "paraphrase", "noto", "noto_distractor",
        "counterfactual", "medqa_es", "medbullets_es", "medxpertqa_es",
        "peru22", "careqa"]


def carga(d, pref, c, alias):
    f = os.path.join(d, f"{pref}__{alias.get(c, c)}.jsonl")
    if not os.path.exists(f):
        return None
    ds = [json.loads(l) for l in open(f)]
    return ds if ds else None


def metricas(ds):
    n = len(ds)
    acc = sum(1 for d in ds if d.get("ok")) / n
    fin = sum(1 for d in ds if d.get("finished")) / n
    th = sorted(d["think_tokens"] for d in ds if d.get("think_tokens") is not None)
    nll = []
    for d in ds:
        s, c = d.get("scores"), d.get("correct")
        if not s or c not in s:
            continue
        mx = max(s.values()); ex = {k: math.exp(v - mx) for k, v in s.items()}
        z = sum(ex.values())
        nll.append(-math.log(max(ex[c] / z, 1e-12)))
    return {"n": n, "acc": acc, "fin": fin,
            "think": th[len(th) // 2] if th else 0,
            "nll": sum(nll) / len(nll) if nll else float("nan")}


def main():
    metrica = sys.argv[1] if len(sys.argv) > 1 else "acc"
    cache = {}
    for eti, d, pref, alias in CORRIDAS:
        for c in CONJ:
            ds = carga(d, pref, c, alias)
            cache[(eti, c)] = metricas(ds) if ds else None

    print(f"\n{'':20s}" + "".join(f"{e:>13s}" for e, *_ in CORRIDAS))
    print("-" * (20 + 13 * len(CORRIDAS)))
    for c in CONJ:
        fila = f"{c:20s}"
        for eti, *_ in CORRIDAS:
            m = cache[(eti, c)]
            fila += f"{m[metrica]:13.4f}" if m else f"{'--':>13s}"
        print(fila)
    print()
    ns = {c: [cache[(e, c)]['n'] if cache[(e, c)] else 0 for e, *_ in CORRIDAS]
          for c in CONJ}
    desc = [c for c, v in ns.items() if len(set(x for x in v if x)) > 1]
    if desc:
        print(f"⚠ n distinto entre corridas en: {desc}")
    faltan = [(e, c) for (e, c), v in cache.items() if v is None]
    if faltan:
        print(f"· celdas sin medir: {len(faltan)} "
              f"({sorted(set(e for e, _ in faltan))})")


if __name__ == "__main__":
    main()
