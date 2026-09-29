#!/usr/bin/env python3
"""
recortar_respuestas.py — quita la re-derivacion redundante de la Respuesta.
===========================================================================
EL PROBLEMA
En los MCQ generados para v5, el modelo razona dentro de `<think>` y luego
VUELVE A RAZONAR en la respuesta. Medido sobre los 12 044:

    CoT        media 701 palabras
    Respuesta  media 365 palabras   <- 34% de los tokens supervisados del item

No es eco literal (solape de 4-gramas = 0.16): son dos derivaciones distintas
del mismo caso. El modelo interpreto el andamio ("analiza el caso, evalua cada
alternativa...") como la especificacion del ENTREGABLE, no del pensamiento; se
ve en la cola del propio think: "Formato de respuesta: Razonamiento paso a
paso, luego la linea final".

Consecuencia de diseño: los MCQ se dosificaron al 5% POR REGISTROS, pero por
TOKENS supervisados —que es lo que ve el gradiente— pesaban el 17.8%.

EL RECORTE
El 75% de las respuestas trae un marcador explicito (`**Conclusión:**`,
`**Respuesta correcta:**`, `**En resumen:**`) y lo que va desde ahi hasta el
final son ~31 palabras ya bien formadas, con la linea `Respuesta: (x)` incluida.
Se conserva eso.

Para el 25% sin marcador NO sirve cortar por numero de frases: aterriza dentro
de la lista de descartes y produce targets que empiezan a media enumeracion
("Ademas, la afirmacion es demasiado absoluta. **e) Incorrecta:** ..."), que
enseñarian al modelo a arrancar la respuesta en mitad de un listado. Se usa en
su lugar el ULTIMO PARRAFO que no forme parte de esa enumeracion; y si no hay
ninguno limpio (0.5% de los casos), se sintetiza una conclusion minima a partir
del texto de la alternativa correcta.

Se verifica que toda respuesta recortada siga terminando con la linea
`Respuesta: (letra)` y con la MISMA letra: esa linea es lo que alinea el target
con el `--elicit_suffix` del arnes, y perderla vaciaria el proposito del corpus.

Uso:
  python3 tools/recortar_respuestas.py --cot gen/cot_mcq.jsonl \\
      --salida gen/cot_mcq_recortado.jsonl
"""
import argparse
import json
import re

RE_MARCA = re.compile(r'\*\*\s*(Conclusi[oó]n|Respuesta correcta|En resumen|'
                      r'S[ií]ntesis)\s*:?\s*\*\*', re.I)
RE_LINEA = re.compile(r'respuesta\s*:\s*\(?\s*([a-e])\s*\)?', re.I)


def letra(t):
    m = list(RE_LINEA.finditer(t))
    return m[-1].group(1).lower() if m else None


# Una linea de la lista de descartes: "* **e) Incorrecta:** ...", "- b) ...".
# Cortar por numero de frases aterriza casi siempre DENTRO de esta lista y
# produce targets que empiezan a media enumeracion ("Ademas, la afirmacion es
# demasiado absoluta. **e) Incorrecta:** ..."), que enseñan al modelo a
# arrancar la respuesta en mitad de un listado. Por eso se descartan.
RE_ITEM_LISTA = re.compile(r'^\s*(?:[*\-+]|\d+\.)?\s*\**\s*[a-eA-E]\)', re.M)


def texto_correcta(pregunta, l):
    """El texto de la alternativa correcta, leido del enunciado del item."""
    m = re.search(rf'^\s*{l}\)\s*(.+?)\s*$', pregunta, re.M)
    return m.group(1).strip() if m else ""


def recorta(resp, pregunta, n_frases):
    """Devuelve (texto, metodo). Nunca devuelve algo sin la linea final, y
    nunca un fragmento que empiece dentro de la lista de descartes."""
    orig = letra(resp)
    if orig is None:
        return resp, "sin_linea_respuesta"
    m = list(RE_LINEA.finditer(resp))[-1]
    linea = resp[m.start():].strip().split("\n")[0]

    ms = list(RE_MARCA.finditer(resp))
    if ms:
        cand = resp[ms[-1].start():].strip()
        if letra(cand) == orig:
            return cand, "marcador"

    # ultimo parrafo que NO sea parte de la enumeracion de alternativas
    antes = resp[:m.start()].strip()
    parrafos = [p.strip() for p in re.split(r'\n\s*\n', antes) if p.strip()]
    for p in reversed(parrafos):
        if RE_ITEM_LISTA.search(p):
            continue
        if len(p.split()) < 8:
            continue
        cand = p + "\n\n" + linea
        if letra(cand) == orig:
            return cand, "ultimo_parrafo"

    # nada limpio que reutilizar: se sintetiza una conclusion minima. Formulaica,
    # pero es una RESPUESTA FINAL: ahi la uniformidad no estorba, y es preferible
    # a un fragmento roto.
    t = texto_correcta(pregunta, orig)
    cand = (f"La alternativa correcta es la {orig}"
            + (f": {t}" if t else "") + ".\n\n" + linea)
    return cand, "sintetizada"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cot", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--frases_sin_marcador", type=int, default=3)
    args = ap.parse_args()

    R = [json.loads(l) for l in open(args.cot) if l.strip()]
    import collections
    met = collections.Counter()
    antes = despues = 0
    fuera = []
    for r in R:
        a = r["Respuesta"]
        b, m = recorta(a, r["Pregunta"], args.frases_sin_marcador)
        met[m] += 1
        antes += len(a.split())
        despues += len(b.split())
        r = dict(r)
        r["Respuesta"] = b
        r["Respuesta_original"] = a if m != "intacto" else None
        fuera.append(r)

    # verificacion: ninguna respuesta puede haber perdido su letra
    malos = [r for r in fuera if letra(r["Respuesta"]) != r.get("correct")]
    print(f">>> {len(R)} items")
    for k, v in met.most_common():
        print(f"    recortado por {k:22s} {v:6d}  ({v/len(R):5.1%})")
    print(f"\n  palabras de Respuesta: {antes/len(R):.0f} -> {despues/len(R):.0f} "
          f"(-{100*(1-despues/antes):.0f}%)")
    if malos:
        raise SystemExit(f"✗ {len(malos)} respuestas quedaron sin la letra correcta "
                         "al final. No escribo nada.")
    print(f"  ✓ las {len(fuera)} conservan su linea `Respuesta: (letra)` con la "
          "misma letra")

    with open(args.salida, "w") as fh:
        for r in fuera:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n✓ {args.salida}")


if __name__ == "__main__":
    main()
