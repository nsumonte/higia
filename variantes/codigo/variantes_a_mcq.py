#!/usr/bin/env python3
"""
variantes_a_mcq.py — pasa el archivo de variantes al esquema MCQ del harness.
=============================================================================
El archivo de variantes trae el enunciado y las alternativas juntos en el
campo `pregunta`. El harness de evaluación (`eval_accuracy.py`) come otro
esquema, el mismo de `questions_mcq_qwen_v3_formatted.json`:

    question_id, stem, options {letra: texto}, correct_letter, answer_text,
    format, y un `prompt` ya renderizado

Este script produce todo menos el `prompt`, porque ese lo agrega
`make_eval_prompts.py` del harness, que replica EXACTAMENTE el render jinja
del entrenamiento. Duplicar ese render acá sería la forma más rápida de
introducir un desajuste silencioso entre SFT y evaluación.

Escribe un archivo por condición:  prompts/mcq_<condicion>.json

Además de los campos que pide el harness, arrastra `parent_numero` y
`variant_type` para poder hacer después el análisis apareado por pregunta.

Uso:
  python3 tools/variantes_a_mcq.py                      # las 6 condiciones
  python3 tools/variantes_a_mcq.py --condiciones noto counterfactual
"""
import argparse
import collections
import json
import re

import rutas

OPT = re.compile(r"^([a-e])\)\s*(.*)$")


def separar(texto):
    """Separa el enunciado del bloque de alternativas.

    Devuelve (stem, {letra: texto}). Las alternativas partidas en varias
    líneas se pegan a la anterior.
    """
    lineas = texto.split("\n")
    corte = next((i for i, ln in enumerate(lineas) if OPT.match(ln.strip())), None)
    if corte is None:
        return None, None
    stem = "\n".join(lineas[:corte]).strip()
    opciones, orden = {}, []
    for ln in lineas[corte:]:
        m = OPT.match(ln.strip())
        if not m:
            if orden and ln.strip():
                opciones[orden[-1]] += " " + ln.strip()
            continue
        opciones[m.group(1)] = m.group(2).strip()
        orden.append(m.group(1))
    return stem, opciones


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=str(rutas.V3),
                    help="archivo de variantes (por defecto el canónico v3)")
    ap.add_argument("--out_dir", default=str(rutas.PROMPTS))
    ap.add_argument("--condiciones", nargs="*", default=rutas.CONDICIONES)
    ap.add_argument("--incluir_needs_review", action="store_true",
                    help="por defecto se descartan los ítems con needs_review=true")
    args = ap.parse_args()

    por_condicion = collections.defaultdict(list)
    descartados = collections.Counter()
    problemas = []

    with open(args.inp) as fh:
        for ln in fh:
            r = json.loads(ln)
            cond = r["variant_type"]
            if cond not in args.condiciones:
                continue
            if r.get("needs_review") and not args.incluir_needs_review:
                descartados[cond] += 1
                continue

            stem, opciones = separar(r["pregunta"])
            if not opciones:
                problemas.append(f"{r['variant_id']}: no se pudo separar el enunciado")
                continue
            letra = str(r["respuesta_correcta"]).lower()
            if letra not in opciones:
                problemas.append(f"{r['variant_id']}: la clave '{letra}' no existe entre las alternativas")
                continue

            por_condicion[cond].append({
                "question_id": r["variant_id"],
                "parent_numero": r["parent_numero"],
                "variant_type": cond,
                "especialidad": r.get("especialidad", ""),
                "stem": stem,
                "options": opciones,
                "correct_letter": letra,
                "answer_text": opciones[letra],
                "format": "mcq",
            })

    rutas.PROMPTS.mkdir(parents=True, exist_ok=True)
    for cond in args.condiciones:
        items = sorted(por_condicion.get(cond, []), key=lambda x: x["parent_numero"])
        if not items:
            print(f"  ⚠ {cond}: 0 ítems, no se escribe archivo")
            continue
        destino = f"{args.out_dir}/mcq_{cond}.json"
        with open(destino, "w") as out:
            json.dump(items, out, ensure_ascii=False, indent=2)
        extra = f", {descartados[cond]} descartados por needs_review" if descartados[cond] else ""
        print(f"  ✓ {cond:16s} {len(items):5d} ítems{extra}  -> {destino}")

    if problemas:
        print(f"\n✗ {len(problemas)} problemas:")
        for p in problemas[:20]:
            print("   ", p)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
