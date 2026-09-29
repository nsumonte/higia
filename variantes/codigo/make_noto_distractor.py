#!/usr/bin/env python3
"""
make_noto_distractor.py — genera la condición de control que faltaba.
=====================================================================
`noto` (ya existente) reemplaza el texto de la alternativa CORRECTA por
"Ninguna de las anteriores": el modelo debe eliminar los distractores y
darse cuenta de que ninguno sirve.

Eso solo no basta. Si la accuracy cae en `noto` no sabemos si el modelo
falló al eliminar o si simplemente evita / prefiere el string "Ninguna de
las anteriores". Este script construye el control:

  noto_distractor : NOTA reemplaza a una alternativa INCORRECTA.
                    La respuesta correcta sigue presente y NO cambia.

Interpretación del par:
  - cae en `noto` y aguanta en `noto_distractor` -> falla al eliminar (competencia)
  - cae en las dos                               -> aversión/atracción al string NOTA
  - aguanta en `noto` y cae en `noto_distractor` -> atracción a la opción rara

CLAVE DEL DISEÑO — emparejamiento posicional
--------------------------------------------
`noto` hereda el sesgo posicional de la clave original (NOTA cae en b/c el
53% de las veces y en e solo el 11%). Para que el control sea comparable,
la posición de NOTA aquí se asigna con una PERMUTACIÓN del mismo multiset
de letras correctas, con la restricción slot != letra_correcta. Así la
distribución marginal de la posición de NOTA es IDÉNTICA a la de `noto`,
y la única diferencia entre las dos condiciones es si la respuesta
verdadera sigue en la lista o no.

Uso:
  python3 make_noto_distractor.py \
      --in  preguntas_eunacom_variantes.jsonl \
      --out variantes_noto_distractor.jsonl
"""
import argparse
import json
import random
import re

import rutas


OPT_RE = re.compile(r"^([a-e])\)\s*(.*)$")
NOTA = "Ninguna de las anteriores"


def split_pregunta(texto):
    """Separa el enunciado del bloque de alternativas.

    Devuelve (stem, {letra: texto}, orden_de_letras). Asume el formato del
    archivo: enunciado, luego una línea por alternativa "x) texto".
    """
    lineas = texto.split("\n")
    corte = None
    for i, ln in enumerate(lineas):
        if OPT_RE.match(ln.strip()):
            corte = i
            break
    if corte is None:
        return None, None, None

    stem = "\n".join(lineas[:corte]).rstrip()
    opciones, orden = {}, []
    for ln in lineas[corte:]:
        m = OPT_RE.match(ln.strip())
        if not m:
            # una alternativa partida en varias líneas: se pega a la anterior
            if orden and ln.strip():
                opciones[orden[-1]] += " " + ln.strip()
            continue
        letra, txt = m.group(1), m.group(2).strip()
        opciones[letra] = txt
        orden.append(letra)
    return stem, opciones, orden


def asignar_slots(correctas, seed=20260826):
    """Permuta el multiset de letras correctas con la restricción slot != correcta.

    `correctas` es la lista de letras correctas en orden de pregunta. Devuelve
    una lista de la misma longitud, misma distribución marginal, sin punto fijo.
    Existe solución mientras ninguna letra supere n/2 (aquí max=337 de 1229).
    """
    rng = random.Random(seed)
    n = len(correctas)
    slots = list(correctas)

    for _ in range(200):
        rng.shuffle(slots)
        conflictos = [i for i in range(n) if slots[i] == correctas[i]]
        # repara por intercambio: busca j tal que el swap resuelva ambos lados
        for i in list(conflictos):
            if slots[i] != correctas[i]:
                continue
            candidatos = list(range(n))
            rng.shuffle(candidatos)
            for j in candidatos:
                if j == i:
                    continue
                if slots[j] != correctas[i] and slots[i] != correctas[j]:
                    slots[i], slots[j] = slots[j], slots[i]
                    break
        if not any(slots[i] == correctas[i] for i in range(n)):
            return slots
    raise RuntimeError("no se pudo asignar slots sin punto fijo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=str(rutas.ENTRADA))
    ap.add_argument("--out", dest="out", default=str(rutas.NOTO_DISTRACTOR))
    ap.add_argument("--seed", type=int, default=20260826)
    args = ap.parse_args()

    originales = []
    with open(args.inp) as fh:
        for ln in fh:
            r = json.loads(ln)
            if r["variant_type"] == "original":
                originales.append(r)
    originales.sort(key=lambda r: r["parent_numero"])
    print(f"originales leídos: {len(originales)}")

    # parseo previo: descartamos lo que no se pueda separar antes de asignar slots
    parseadas = []
    for r in originales:
        stem, opciones, orden = split_pregunta(r["pregunta"])
        L = r["respuesta_correcta"]
        if not opciones or L not in opciones or len(opciones) < 3:
            print(f"  ! salto {r['variant_id']}: no parseable o clave ausente")
            continue
        parseadas.append((r, stem, opciones, orden))
    print(f"parseadas: {len(parseadas)}")

    correctas = [r["respuesta_correcta"] for r, _, _, _ in parseadas]
    slots = asignar_slots(correctas, seed=args.seed)

    n_out = 0
    with open(args.out, "w") as out:
        for (r, stem, opciones, orden), slot in zip(parseadas, slots):
            L = r["respuesta_correcta"]
            assert slot != L, "el slot de NOTA nunca puede ser la correcta"
            if slot not in opciones:
                # la pregunta tiene menos alternativas que el slot sorteado:
                # cae a la última alternativa distinta de la correcta
                cand = [x for x in orden if x != L]
                slot = cand[-1]

            reemplazado = opciones[slot]
            nuevas = dict(opciones)
            nuevas[slot] = NOTA

            bloque = "\n".join(f"{x}) {nuevas[x]}" for x in orden)
            out.write(json.dumps({
                "variant_id": f"{r['variant_id'].split('__')[0]}__noto_distractor__0",
                "parent_numero": r["parent_numero"],
                "variant_type": "noto_distractor",
                "pregunta": f"{stem}\n{bloque}",
                "respuesta_correcta": L,          # NO cambia: la correcta sigue presente
                "especialidad": r.get("especialidad", ""),
                "needs_review": False,            # transformación mecánica
                "meta": json.dumps({
                    "nota_slot": slot,
                    "texto_reemplazado": reemplazado,
                    "correcta": L,
                }, ensure_ascii=False),
            }, ensure_ascii=False) + "\n")
            n_out += 1

    print(f"escritas {n_out} variantes en {args.out}")


if __name__ == "__main__":
    main()
