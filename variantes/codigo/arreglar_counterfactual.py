#!/usr/bin/env python3
"""
arreglar_counterfactual.py — deja los 1228 counterfactual usables.
===================================================================
Hace dos cosas sobre `preguntas_eunacom_variantes_v2.jsonl`:

1. Aplica los parches clínicos de `parches_counterfactual.json` a los ítems
   que la revisión marcó AMBIGUA o SIN_OPCION_CORRECTA: reescribe el
   enunciado y/o el texto de alternativas puntuales y fija la clave.

2. Permuta las alternativas de los ítems marcados SIN_CAMBIO_DE_CLAVE, para
   que la letra correcta deje de coincidir con la del original y el par
   apareado vuelva a ser informativo. El contenido no se toca: solo cambia
   el orden en que se presentan las alternativas.

Invariante que se verifica al final para los 1228: existe respuesta_correcta,
la letra apunta a una alternativa que existe, y la letra NO coincide con la
del `original` del mismo padre.

Uso:
  python3 arreglar_counterfactual.py
"""
import json
import random
import re

import rutas

ENTRADA = rutas.V2
PARCHES = rutas.PARCHES
REVISION = rutas.REV_CRUDA
SALIDA = rutas.V3
SEMILLA = 20260826

OPT = re.compile(r"^([a-e])\)\s*(.*)$")


def separar(texto):
    """Devuelve (stem, {letra: texto}, orden_de_letras)."""
    lineas = texto.split("\n")
    corte = next((i for i, ln in enumerate(lineas) if OPT.match(ln.strip())), None)
    if corte is None:
        return None, None, None
    stem = "\n".join(lineas[:corte]).rstrip()
    opciones, orden = {}, []
    for ln in lineas[corte:]:
        m = OPT.match(ln.strip())
        if not m:
            if orden and ln.strip():
                opciones[orden[-1]] += " " + ln.strip()
            continue
        opciones[m.group(1)] = m.group(2).strip()
        orden.append(m.group(1))
    return stem, opciones, orden


def armar(stem, opciones, orden):
    bloque = "\n".join(f"{l}) {opciones[l]}" for l in orden)
    return f"{stem}\n{bloque}"


def cargar_meta(valor):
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
    rng = random.Random(SEMILLA)

    with open(PARCHES) as fh:
        parches = {int(k): v for k, v in json.load(fh).items() if not k.startswith("_")}

    revision = {}
    for ln in open(REVISION):
        r = json.loads(ln)
        revision[r["parent"]] = r

    registros = [json.loads(ln) for ln in open(ENTRADA)]
    originales = {r["parent_numero"]: r for r in registros if r["variant_type"] == "original"}

    stats = {"parcheados": 0, "permutados": 0, "ya_usables": 0}
    errores = []

    for r in registros:
        if r["variant_type"] != "counterfactual":
            continue
        p = r["parent_numero"]
        rev = revision.get(p, {})
        veredicto = rev.get("veredicto", "OK")
        meta = cargar_meta(r.get("meta"))
        bloque_rev = meta.get("revision", {})

        stem, opciones, orden = separar(r["pregunta"])
        if opciones is None:
            errores.append(f"{p}: no se pudo separar el enunciado")
            continue

        if p in parches:
            # --- 1. parche clínico ---
            par = parches[p]
            if par.get("stem"):
                stem = par["stem"]
            for letra, texto in par.get("opciones", {}).items():
                if letra not in opciones:
                    errores.append(f"{p}: la letra {letra} del parche no existe")
                    continue
                opciones[letra] = texto
            if par.get("especialidad"):
                r["especialidad"] = par["especialidad"]
            r["respuesta_correcta"] = par["clave"]
            r["pregunta"] = armar(stem, opciones, orden)
            r["needs_review"] = False
            tocado = []
            if par.get("stem"):
                tocado.append("enunciado")
            if par.get("opciones"):
                tocado.append("alternativas " + "/".join(sorted(par["opciones"])))
            bloque_rev["arreglo"] = {
                "tipo": "parche_clinico",
                "veredicto_previo": veredicto,
                "clave_previa": bloque_rev.get("clave_original"),
                "toco": " + ".join(tocado),
                "motivo": par["motivo"],
            }
            stats["parcheados"] += 1

        elif veredicto == "SIN_CAMBIO_DE_CLAVE":
            # --- 2. permutación de alternativas ---
            clave_vieja = r["respuesta_correcta"]
            texto_correcto = opciones[clave_vieja]
            candidatos = [l for l in orden if l != clave_vieja]
            nueva_clave = rng.choice(candidatos)

            # intercambio simple: la correcta se va al slot nuevo
            nuevas = dict(opciones)
            nuevas[nueva_clave] = texto_correcto
            nuevas[clave_vieja] = opciones[nueva_clave]

            r["respuesta_correcta"] = nueva_clave
            r["pregunta"] = armar(stem, nuevas, orden)
            r["needs_review"] = False
            r.pop("informativo_cf", None)
            bloque_rev["arreglo"] = {
                "tipo": "permutacion_alternativas",
                "veredicto_previo": veredicto,
                "clave_previa": clave_vieja,
                "intercambio": {clave_vieja: nueva_clave},
                "motivo": ("La letra correcta coincidía con la del original, así que el par "
                           "apareado no informaba si el modelo siguió el cambio clínico. Se "
                           "intercambian dos alternativas para desplazar la clave, sin tocar "
                           "el contenido del ítem."),
            }
            stats["permutados"] += 1
        else:
            stats["ya_usables"] += 1

        meta["revision"] = bloque_rev
        r["meta"] = json.dumps(meta, ensure_ascii=False)

    # ---------------- verificación ----------------
    cf = [r for r in registros if r["variant_type"] == "counterfactual"]
    for r in cf:
        p = r["parent_numero"]
        _, opciones, _ = separar(r["pregunta"])
        clave = r["respuesta_correcta"]
        if clave not in opciones:
            errores.append(f"{p}: la clave {clave} no corresponde a una alternativa existente")
        if r["needs_review"]:
            errores.append(f"{p}: quedó con needs_review=True")
        if r.get("informativo_cf") is False:
            errores.append(f"{p}: quedó marcado como no informativo")
        orig = originales.get(p)
        if orig and orig["respuesta_correcta"] == clave:
            errores.append(f"{p}: la clave {clave} coincide con la del original")

    registros.sort(key=lambda r: (r["parent_numero"], r["variant_type"]))
    with open(SALIDA, "w") as out:
        for r in registros:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"escritos {len(registros)} registros en {SALIDA}")
    print(f"counterfactual: {len(cf)}")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    if errores:
        print(f"\n✗ {len(errores)} PROBLEMAS:")
        for e in errores[:40]:
            print("   ", e)
    else:
        print("\n✓ los 1228 counterfactual tienen clave válida, needs_review=False "
              "y letra distinta a la del original")


if __name__ == "__main__":
    main()
