#!/usr/bin/env python3
"""
limpiar_corpus.py — filtra el corpus por CONTENIDO, no por presencia de clave.
=============================================================================
El trainer filtra así (SFT_stage1_v3.py:101 y :472):

    if all(k in da for k in ["Pregunta", "Respuesta"]):

o sea que comprueba que las CLAVES existan, no que los valores tengan algo.
El corpus v4 trae las 4 claves en los 119.455 registros, pero 1.004 tienen
strings vacíos y 1.000 tienen Pregunta **y** Respuesta vacías. El log de la
corrida top25 de 1 época lo confirma:

    Datos originales: 119455 | Datos válidos: 119455

Cero filtrados. Esos 1.000 entrenan al modelo con un turno de usuario vacío y
un target `## Thinking\\n\\n{cot}\\n\\n## Final Response\\n\\n` seguido de
`<|im_end|>`: razonamiento largo sin pregunta y respuesta final vacía.

Este script escribe un corpus limpio, sin tocar el trainer compartido.
Además reporta las estadísticas de tokens, que es lo que dice cuánto material
ve realmente el modelo.

Uso:
  python3 tools/limpiar_corpus.py \
      --in  /home/nvidia/higia/shared/data/corpus_v4_119455.json \
      --out /home/nvidia/higia/shared/data/corpus_v4_limpio.json
"""
import argparse
import collections
import json


def valido(da):
    """Un registro sirve si pregunta y respuesta tienen contenido real."""
    p = da.get("Pregunta")
    r = da.get("Respuesta")
    return isinstance(p, str) and p.strip() and isinstance(r, str) and r.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=None,
                    help="si se pasa, calcula estadísticas de tokens del corpus limpio")
    ap.add_argument("--muestra", type=int, default=5000,
                    help="ejemplos a tokenizar para las estadísticas")
    args = ap.parse_args()

    datos = json.load(open(args.inp))
    print(f"registros de entrada: {len(datos):,}")

    buenos, malos = [], collections.Counter()
    for da in datos:
        if valido(da):
            buenos.append(da)
        else:
            p_ok = isinstance(da.get("Pregunta"), str) and da["Pregunta"].strip()
            r_ok = isinstance(da.get("Respuesta"), str) and da["Respuesta"].strip()
            if not p_ok and not r_ok:
                malos["ambos vacíos"] += 1
            elif not p_ok:
                malos["Pregunta vacía"] += 1
            else:
                malos["Respuesta vacía"] += 1

    print(f"descartados         : {sum(malos.values()):,}")
    for k, v in malos.most_common():
        print(f"    {k:20s} {v:,}")
    print(f"registros válidos   : {len(buenos):,}")

    con_cot = sum(1 for d in buenos if d.get("Razonamiento_Complejo"))
    print(f"con Razonamiento_Complejo: {con_cot:,} ({con_cot/len(buenos):.1%})")

    with open(args.out, "w") as fh:
        json.dump(buenos, fh, ensure_ascii=False)
    print(f"\n✓ escrito {args.out}")

    if not args.tokenizer:
        return

    # ---------------- estadísticas de tokens ----------------
    import random
    from jinja2 import Template
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    tmpl = Template(tok.chat_template)
    kw = dict(bos_token=tok.bos_token, eos_token=tok.eos_token,
              system_message="Eres un asistente médico experto. "
                             "Responde de forma precisa y razonada.")

    def largos(da):
        a = (f"## Thinking\n\n{da['Razonamiento_Complejo']}\n\n"
             f"## Final Response\n\n{da['Respuesta']}"
             if da.get("Razonamiento_Complejo") else da["Respuesta"])
        full = tmpl.render(messages=[{"role": "user", "content": da["Pregunta"]},
                                     {"role": "assistant", "content": a}],
                           add_generation_prompt=False, **kw)
        q = tmpl.render(messages=[{"role": "user", "content": da["Pregunta"]}],
                        add_generation_prompt=True, **kw)
        n_full = len(tok.encode(full, add_special_tokens=False))
        n_q = len(tok.encode(q, add_special_tokens=False))
        return n_full, n_q

    random.seed(0)
    m = random.sample(buenos, min(args.muestra, len(buenos)))
    tot, sup = [], []
    for da in m:
        n_full, n_q = largos(da)
        tot.append(n_full)
        sup.append(n_full - n_q)     # los tokens con label != -100

    tot.sort(); sup.sort()
    n = len(m)
    esc = len(buenos) / n

    def pct(v, p):
        return v[min(int(p * len(v)), len(v) - 1)]

    print(f"\n=== tokens (muestra de {n:,} ejemplos) ===")
    print(f"secuencia completa : p50={pct(tot,.5)}  p90={pct(tot,.9)}  "
          f"p99={pct(tot,.99)}  max={tot[-1]}")
    print(f"SUPERVISADOS       : p50={pct(sup,.5)}  p90={pct(sup,.9)}  "
          f"p99={pct(sup,.99)}  max={sup[-1]}")
    print(f"\nextrapolado al corpus limpio ({len(buenos):,} ejemplos):")
    print(f"  tokens totales     ≈ {int(sum(tot)*esc):,}")
    print(f"  tokens SUPERVISADOS ≈ {int(sum(sup)*esc):,}   <- lo que el modelo aprende a emitir")
    print(f"  por época a 3 épocas ≈ {int(sum(sup)*esc*3):,} supervisados en total")


if __name__ == "__main__":
    main()
