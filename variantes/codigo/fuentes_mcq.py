#!/usr/bin/env python3
"""
fuentes_mcq.py — descarga y normaliza las fuentes de preguntas de alternativas.
==============================================================================
`corpus_v4_limpio.json` no tiene MCQ: solo el 3.3% de las preguntas trae líneas
tipo `a) ...` y **ninguna** de las 118 451 respuestas es una letra. El eval, en
cambio, es MCQ puro y decide leyendo los logits de letra después de
`\\n\\nRespuesta: (`. El modelo se entrena en una tarea y se mide en otra.

Esto normaliza dos fuentes públicas al mismo esquema:

  casimedicos  HiTZ/casimedicos-exp (es) · 622 ítems · CC-BY-4.0
               Exámenes MIR con viñeta clínica. Trae `full_answer`, una
               explicación escrita por médicos, y `explanations`, que mapea
               qué trozo de esa explicación justifica qué opción. Es
               exactamente el razonamiento DISCRIMINATIVO que falta en el
               corpus: no "cuál es el diagnóstico" sino "por qué la b no".

  headqa       alesi12/head_qa_v2 (es) · 12 751 ítems
               Diez años de exámenes MIR/FIR/QIR/EIR/PIR. Sin explicación, hay
               que generarla. Cubre biología, química y psicología además de
               medicina, así que conviene filtrar por categoría.

Esquema de salida (una lista JSON):

    id           str    "<fuente>_<id_original>"
    fuente       str    casimedicos | headqa
    stem         str    la viñeta / pregunta
    options      dict   {"a": "...", ..., "e": "..."}  ya reetiquetado a letras
    correct      str    la letra correcta
    explicacion  str    la explicación de referencia, "" si no hay
    meta         dict   year, category/type, id original

Las opciones originales vienen numeradas (1..5 en las dos fuentes); aquí se
reetiquetan a a..e conservando el orden, y `correct` se traduce en consecuencia.

Uso:
  python3 tools/fuentes_mcq.py --salida data/mcq_fuentes.json
  python3 tools/fuentes_mcq.py --solo casimedicos --salida data/casimedicos.json
"""
import argparse
import json
import os

LETRAS = "abcdefghij"


def _letras(opciones_ordenadas):
    """[(clave_original, texto)] -> ({letra: texto}, {clave_original: letra})"""
    op, mapa = {}, {}
    for i, (k, txt) in enumerate(opciones_ordenadas):
        if i >= len(LETRAS):
            break
        op[LETRAS[i]] = str(txt).strip()
        mapa[str(k)] = LETRAS[i]
    return op, mapa


def carga_casimedicos():
    from datasets import load_dataset
    d = load_dataset("HiTZ/casimedicos-exp", "es")
    out = []
    for split in d:
        for r in d[split]:
            ops = r["options"] or {}
            # las claves son "1".."5" y alguna puede venir vacia o None
            pares = [(k, v) for k, v in sorted(ops.items(), key=lambda x: int(x[0]))
                     if v is not None and str(v).strip()]
            if len(pares) < 2:
                continue
            op, mapa = _letras(pares)
            corr = mapa.get(str(r["correct_option"]))
            if corr is None:
                continue
            out.append({
                "id": f"casimedicos_{r['id']}",
                "fuente": "casimedicos",
                "stem": str(r["full_question"]).strip(),
                "options": op,
                "correct": corr,
                "explicacion": str(r.get("full_answer") or "").strip(),
                "meta": {"year": r.get("year"), "tipo": r.get("type"),
                         "split": split, "id_orig": r["id"]},
            })
    return out


# HEAD-QA trae preguntas ancladas a una imagen ("Pregunta vinculada a la imagen
# nº1 ..."). Sin la imagen son irresolubles y meterlas al corpus enseñaria a
# adivinar. Se detectan por el campo `image` y, por si acaso, por el enunciado.
RE_IMAGEN = None


def _es_de_imagen(r):
    import re as _re
    global RE_IMAGEN
    if RE_IMAGEN is None:
        RE_IMAGEN = _re.compile(r"vinculada a la imagen|ver imagen|la imagen n", _re.I)
    if r.get("image"):
        return True
    return bool(RE_IMAGEN.search(str(r.get("qtext") or "")))


def carga_headqa(categorias=None):
    from datasets import load_dataset
    d = load_dataset("alesi12/head_qa_v2", "es")
    out, n_img, n_cat = [], 0, 0
    for split in d:
        for r in d[split]:
            if _es_de_imagen(r):
                n_img += 1
                continue
            if categorias and str(r.get("category")) not in categorias:
                n_cat += 1
                continue
            ans = r["answers"] or []
            pares = [(a["aid"], a["atext"]) for a in sorted(ans, key=lambda a: a["aid"])
                     if a.get("atext") and str(a["atext"]).strip()]
            if len(pares) < 2:
                continue
            op, mapa = _letras(pares)
            corr = mapa.get(str(r["ra"]))
            if corr is None:
                continue
            # `qid` REINICIA por categoria y por año: headqa_1_2013 existe en las
            # 6 categorias. Sin la categoria en el id, 12 723 items colapsan a
            # 2 200 ids y cualquier dedup o filtrado por id borra de mas.
            out.append({
                "id": f"headqa_{r.get('category')}_{r.get('year')}_{r['qid']}",
                "fuente": "headqa",
                "stem": str(r["qtext"]).strip(),
                "options": op,
                "correct": corr,
                "explicacion": "",
                "meta": {"year": r.get("year"), "categoria": r.get("category"),
                         "split": split, "id_orig": r["qid"],
                         "cuaderno": r.get("name")},
            })
    if n_img:
        print(f"  {'':14s} {n_img:6d} descartados por depender de una imagen")
    if n_cat:
        print(f"  {'':14s} {n_cat:6d} descartados por categoria")
    return out


CARGADORES = {"casimedicos": carga_casimedicos, "headqa": carga_headqa}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default="data/mcq_fuentes.json")
    ap.add_argument("--solo", nargs="*", default=list(CARGADORES))
    ap.add_argument("--categorias", nargs="*", default=None,
                    help="headqa: filtra por categoria (medicine, nursing, "
                         "pharmacology, biology, chemistry, psychology). "
                         "Sin esto entran todas.")
    args = ap.parse_args()

    todo = []
    for nombre in args.solo:
        if nombre not in CARGADORES:
            raise SystemExit(f"✗ fuente desconocida: {nombre}. "
                             f"Disponibles: {', '.join(CARGADORES)}")
        items = (CARGADORES[nombre](args.categorias) if nombre == "headqa"
                 else CARGADORES[nombre]())
        print(f"  {nombre:14s} {len(items):6d} items")
        n_exp = sum(1 for i in items if i["explicacion"])
        print(f"  {'':14s} {n_exp:6d} con explicacion de referencia")
        from collections import Counter
        n_op = Counter(len(i["options"]) for i in items)
        print(f"  {'':14s} opciones por item: {dict(sorted(n_op.items()))}")
        from collections import Counter
        cats = Counter(i["meta"].get("categoria") or i["meta"].get("tipo")
                       for i in items)
        if len(cats) > 1:
            print(f"  {'':14s} categorias: " + ", ".join(
                f"{k}={v}" for k, v in cats.most_common(8)))
        todo.extend(items)

    ids = [i["id"] for i in todo]
    if len(set(ids)) != len(ids):
        from collections import Counter
        dup = Counter(ids).most_common(3)
        raise SystemExit(f"✗ ids duplicados: {len(ids)-len(set(ids))} colisiones. "
                         f"Ej: {dup}. El id tiene que ser unico o el dedup y el "
                         "filtrado por contaminacion borran de mas.")
    print(f"  ✓ {len(ids)} ids unicos")

    os.makedirs(os.path.dirname(args.salida) or ".", exist_ok=True)
    with open(args.salida, "w") as fh:
        json.dump(todo, fh, ensure_ascii=False, indent=1)
    print(f"\n✓ {len(todo)} items -> {args.salida}")
    print("  SIGUIENTE PASO OBLIGATORIO, antes de usarlos:")
    print("    python3 tools/contaminacion.py --mcq " + args.salida)


if __name__ == "__main__":
    main()
