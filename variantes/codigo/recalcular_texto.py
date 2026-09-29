#!/usr/bin/env python3
"""
recalcular_texto.py — arregla el parser de texto sin volver a generar.
=====================================================================
El parser de `eval_accuracy.py` hace:

    seg = gtxt.split("## Final Response", 1)[1] if "## Final Response" in gtxt else gtxt

o sea que si la generación se cortó ANTES de emitir "## Final Response",
busca la letra en el razonamiento completo. Y el patrón `\\b([a-e])\\)`
engancha con la enumeración de alternativas que el modelo hace mientras
razona ("Veamos las opciones: a) ..."), devolviendo casi siempre la letra
`a` sin ninguna relación con la conclusión.

Consecuencia medida en el checkpoint top25 (n=71, condición original):

    subgrupo                        acuerdo elicit/texto
    CON "## Final Response"                 1.000
    SIN  "## Final Response"                0.357   <- artefacto del parser

Es decir que el `agree_elic_text` bajo de los modelos que no terminan NO es
inconsistencia del modelo: es el parser leyendo la enumeración. Un modelo que
nunca declaró su respuesta final es genuinamente **imparseable**, y eso es un
`None` que el harness ya excluye del estadístico, no una letra inventada.

Este script recalcula `pred_text` sobre el campo `response` ya guardado:

  * si la generación no alcanzó "## Final Response"  -> None (imparseable)
  * si alcanzó, se trunca el bucle y se parsea solo el primer bloque

Agrega los campos `pred_text_v2` y `agree_v2` sin borrar los originales, de
modo que se puede comparar. NO toca el harness compartido de
`~/higia/shared/tools/`, que lo usan otros proyectos.

Uso:
  python3 tools/recalcular_texto.py --resultados 'eval_out/*.jsonl'
  python3 tools/recalcular_texto.py --resultados 'eval_out/*.jsonl' --escribir
"""
import argparse
import collections
import glob
import json
import re

MARCAS = ("## Final Response", "## Thinking")
PATRONES = [
    r"\(([a-e])\)",
    r"respuesta\s*(?:final|correcta)?\s*:\s*\(?([a-e])\b",
    r"\b([a-e])\)",
    r"alternativa\s*:?\s*\(?([a-e])\b",
    r"opci[oó]n\s*:?\s*\(?([a-e])\b",
    r"letra\s*:?\s*\(?([a-e])\b",
]


def primer_bloque(texto):
    """Devuelve el primer bloque de respuesta final, o None si no hay.

    Todo lo que venga tras un segundo "## Final Response" o "## Thinking" es
    repetición del bucle y se descarta.
    """
    i = texto.find("## Final Response")
    if i < 0:
        return None
    resto = texto[i + len("## Final Response"):]
    cortes = [c for c in (resto.find(m) for m in MARCAS) if c >= 0]
    return resto[: min(cortes)] if cortes else resto


def parsear(texto, options):
    """Igual que el parser del harness, pero solo sobre el bloque final."""
    seg = primer_bloque(texto)
    if seg is None:
        return None            # el modelo nunca declaró su respuesta
    low = seg.lower()
    for pat in PATRONES:
        m = re.search(pat, low)
        if m:
            return m.group(1)
    mejor = None
    for l, txt in (options or {}).items():
        if txt and txt.strip().lower() in low:
            if mejor is None or len(txt) > len(options[mejor]):
                mejor = l
    return mejor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultados", required=True, help="jsonl o glob de eval_out")
    ap.add_argument("--prompts_dir", default="prompts",
                    help="para recuperar las `options` de cada pregunta")
    ap.add_argument("--escribir", action="store_true",
                    help="reescribe los jsonl agregando pred_text_v2 y agree_v2")
    args = ap.parse_args()

    # opciones por question_id, de todos los *_formatted.json disponibles
    opciones = {}
    for f in glob.glob(f"{args.prompts_dir}/preguntas_*_formatted.json"):
        for q in json.load(open(f)):
            opciones[q["question_id"]] = q.get("options")

    rutas = sorted(glob.glob(args.resultados))
    if not rutas:
        raise SystemExit(f"✗ no hay archivos que calcen con {args.resultados}")

    print(f"{'archivo':44s} {'n':>5s} {'acuerdo v1':>11s} {'acuerdo v2':>11s} "
          f"{'imparseables':>13s}")
    print("-" * 90)
    for ruta in rutas:
        filas = [json.loads(l) for l in open(ruta) if l.strip()]
        if not filas:
            continue
        tabla = collections.Counter()
        for f in filas:
            f["pred_text_v2"] = parsear(f.get("response", ""), opciones.get(f["qid"]))
            f["agree_v2"] = (f["pred_text_v2"] == f["pred_elicit"]
                             if f["pred_text_v2"] else None)
            tabla["sin_bloque"] += f["pred_text_v2"] is None

        v1 = [f for f in filas if f.get("pred_text") is not None]
        v2 = [f for f in filas if f["pred_text_v2"] is not None]
        ac1 = sum(f["pred_text"] == f["pred_elicit"] for f in v1) / len(v1) if v1 else float("nan")
        ac2 = sum(f["pred_text_v2"] == f["pred_elicit"] for f in v2) / len(v2) if v2 else float("nan")
        nombre = ruta.split("/")[-1]
        print(f"{nombre:44s} {len(filas):5d} {ac1:11.3f} {ac2:11.3f} "
              f"{tabla['sin_bloque']:13d}")

        if args.escribir:
            with open(ruta, "w") as out:
                for f in filas:
                    out.write(json.dumps(f, ensure_ascii=False) + "\n")

    if args.escribir:
        print("\n✓ archivos reescritos con pred_text_v2 y agree_v2")
    else:
        print("\n(dry-run: nada se escribió. Agrega --escribir para persistirlo)")
    print("\nEl acuerdo v2 es el que hay que reportar: v1 cuenta como 'desacuerdo' "
          "las respuestas\nque el modelo nunca terminó, que en rigor son imparseables.")


if __name__ == "__main__":
    main()
