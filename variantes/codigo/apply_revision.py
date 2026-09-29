#!/usr/bin/env python3
"""
apply_revision.py — construye el archivo de variantes revisado.
================================================================
Toma el archivo original de variantes, le agrega la condición
`noto_distractor` que faltaba (punto 1) y aplica el resultado de la
revisión clínica de los counterfactual (punto 2).

Qué hace con cada veredicto de revision_counterfactual.jsonl:

  OK                   -> needs_review = false  (clave validada)
  CLAVE_ERRONEA        -> corrige respuesta_correcta a `clave_propuesta`,
                          needs_review = false, y deja constancia en meta
  AMBIGUA              -> needs_review = true   (dos o más alternativas
                          defendibles: EXCLUIR del análisis principal)
  SIN_OPCION_CORRECTA  -> needs_review = true   (ítem roto: EXCLUIR)
  SIN_CAMBIO_DE_CLAVE  -> needs_review = false, pero la letra correcta
                          coincide con la del original, así que el ítem no
                          sirve para la condición counterfactual: se marca
                          con `informativo_cf = false`

Todo ítem revisado recibe en `meta` un bloque `revision` con el veredicto,
la nota y la clave original, de modo que nada se pierde.

Uso:
  python3 apply_revision.py
"""
import json

import rutas

ARCHIVO_ORIGINAL = rutas.ENTRADA
ARCHIVO_NOTO_DIST = rutas.NOTO_DISTRACTOR
ARCHIVO_REVISION = rutas.REV_CRUDA
ARCHIVO_SALIDA = rutas.V2

# veredictos que dejan el ítem fuera del análisis principal
EXCLUYENTES = {"AMBIGUA", "SIN_OPCION_CORRECTA"}


def cargar_meta(valor):
    """El campo meta viene como string JSON, string vacío o texto libre."""
    if not valor:
        return {}
    if isinstance(valor, dict):
        return valor
    try:
        d = json.loads(valor)
        return d if isinstance(d, dict) else {"_raw": valor}
    except json.JSONDecodeError:
        return {"_raw": valor}


def main():
    revision = {}
    with open(ARCHIVO_REVISION) as fh:
        for ln in fh:
            r = json.loads(ln)
            revision[r["parent"]] = r

    registros = []
    with open(ARCHIVO_ORIGINAL) as fh:
        for ln in fh:
            registros.append(json.loads(ln))
    with open(ARCHIVO_NOTO_DIST) as fh:
        for ln in fh:
            registros.append(json.loads(ln))

    stats = {"revisados": 0, "claves_corregidas": 0, "excluidos": 0,
             "no_informativos": 0, "sin_revision": 0}

    for r in registros:
        if r["variant_type"] != "counterfactual":
            continue
        rev = revision.get(r["parent_numero"])
        if rev is None:
            stats["sin_revision"] += 1
            continue

        stats["revisados"] += 1
        veredicto = rev["veredicto"]
        meta = cargar_meta(r.get("meta"))
        bloque = {"veredicto": veredicto, "clave_original": r["respuesta_correcta"]}
        if rev.get("nota"):
            bloque["nota"] = rev["nota"]

        if veredicto == "CLAVE_ERRONEA":
            bloque["clave_corregida"] = rev["clave_propuesta"]
            r["respuesta_correcta"] = rev["clave_propuesta"]
            r["needs_review"] = False
            stats["claves_corregidas"] += 1
        elif veredicto in EXCLUYENTES:
            r["needs_review"] = True
            stats["excluidos"] += 1
        else:
            r["needs_review"] = False
            if veredicto == "SIN_CAMBIO_DE_CLAVE":
                r["informativo_cf"] = False
                stats["no_informativos"] += 1

        meta["revision"] = bloque
        r["meta"] = json.dumps(meta, ensure_ascii=False)

    registros.sort(key=lambda r: (r["parent_numero"], r["variant_type"]))
    with open(ARCHIVO_SALIDA, "w") as out:
        for r in registros:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"escritos {len(registros)} registros en {ARCHIVO_SALIDA}")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
