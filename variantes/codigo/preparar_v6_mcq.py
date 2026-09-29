#!/usr/bin/env python3
"""
preparar_v6_mcq.py — extrae los MCQ de corpus_v6 y les quita el sesgo de clave.
==============================================================================
`corpus_v6_mas_refuerzo.json` trae 2702 items de alternativas (kind C / mcq /
mcq_razonada) en formato de chat, con la respuesta como una letra suelta. Antes
de generarles razonamiento hay que arreglar un problema grave:

    distribucion de la clave original:  A=2080  B=391  C=185  D=41  E=5

El 77% son "A". Entrenar con eso enseña a responder A, y ademas contaminaria el
CoT generado: el modelo veria 2080 razonamientos que terminan en la primera
alternativa. Se rebaraja con una permutacion por item, deterministica
(`--semilla`), y la clave se remapea en consecuencia.

Salida: el esquema que espera `generar_cot_mcq.py`, con las alternativas ya en
minusculas a..e.

Uso:
  python3 tools/preparar_v6_mcq.py --salida data/mcq_v6.json
  python3 tools/preparar_v6_mcq.py --salida data/mcq_v6.json --no_barajar   # A/B
"""
import argparse
import collections
import json
import random
import re

LETRAS = "abcde"
RE_OPC = re.compile(r'^\s*([A-E])\)\s*(.+?)\s*$', re.M)
RE_CLAVE = re.compile(r'^\s*([A-E])\b|correcta es\s+([A-E])\b', re.I)


def enunciado_y_opciones(user):
    """Separa el enunciado de las alternativas. Las opciones empiezan en la
    primera linea con formato 'X) ...'."""
    ops = RE_OPC.findall(user)
    if not ops:
        return None, None
    prim = RE_OPC.search(user)
    return user[:prim.start()].strip(), dict(ops)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/home/nvidia/corpus_v6_mas_refuerzo.json")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--no_barajar", action="store_true")
    args = ap.parse_args()

    c = json.load(open(args.corpus))
    MCQ = [r for r in c if r.get("kind") in ("C", "mcq", "mcq_razonada")]
    print(f">>> {len(MCQ)} items de alternativas en el corpus")

    out, saltados = [], collections.Counter()
    antes, despues = collections.Counter(), collections.Counter()
    vistos = set()
    for i, r in enumerate(MCQ):
        u = str([m["content"] for m in r["messages"] if m["role"] == "user"][0])
        a = str([m["content"] for m in r["messages"] if m["role"] == "assistant"][0]).strip()
        stem, ops = enunciado_y_opciones(u)
        if not ops or len(ops) < 2:
            saltados["sin_opciones"] += 1
            continue
        m = RE_CLAVE.match(a) or RE_CLAVE.search(a)
        if not m:
            saltados["sin_clave"] += 1
            continue
        corr = (m.group(1) or m.group(2)).upper()
        if corr not in ops:
            saltados["clave_fuera_de_opciones"] += 1
            continue
        # dedup por enunciado: hay 127 duplicados en el corpus
        k = stem[:200]
        if k in vistos:
            saltados["duplicado"] += 1
            continue
        vistos.add(k)
        antes[corr] += 1

        orden = sorted(ops)                      # A..E original
        if not args.no_barajar:
            # RNG por item: reproducible y sin correlacion entre items
            random.Random(args.semilla * 100003 + i).shuffle(orden)
        nuevas, nueva_corr = {}, None
        for j, viejo in enumerate(orden):
            if j >= len(LETRAS):
                break
            nuevas[LETRAS[j]] = ops[viejo]
            if viejo == corr:
                nueva_corr = LETRAS[j]
        if nueva_corr is None:
            saltados["clave_perdida_al_barajar"] += 1
            continue
        despues[nueva_corr] += 1

        expl = a if r["kind"] == "mcq_razonada" and len(a.split()) > 5 else ""
        out.append({
            "id": f"v6_{r.get('kind')}_{i}",
            "fuente": "v6_pubmed",
            "stem": stem,
            "options": nuevas,
            "correct": nueva_corr,
            "explicacion": expl,
            "meta": {"kind": r.get("kind"), "doi": r.get("doi"),
                     "modelo_origen": r.get("modelo"),
                     "clave_original": corr},
        })

    print(f">>> {len(out)} items utiles")
    if saltados:
        for k, v in saltados.most_common():
            print(f"    saltados por {k}: {v}")
    n = sum(antes.values()) or 1
    print(f"\n  clave ANTES : " + "  ".join(
        f"{k}={antes[k]:4d} ({antes[k]/n:4.0%})" for k in "ABCDE"))
    m = sum(despues.values()) or 1
    print(f"  clave DESPUES: " + "  ".join(
        f"{k}={despues[k]:4d} ({despues[k]/m:4.0%})" for k in LETRAS))

    with open(args.salida, "w") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"\n✓ {args.salida}")
    print("  SIGUIENTE: python3 tools/contaminacion.py --mcq " + args.salida)


if __name__ == "__main__":
    main()
