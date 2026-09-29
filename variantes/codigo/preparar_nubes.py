#!/usr/bin/env python3
"""
preparar_nubes.py — NUBes (BRAT standoff) -> items de evaluación frase a frase.
================================================================================
QUE MIDE NUBES QUE NO MIDE NADA MAS DE LO QUE HEMOS CORRIDO
Todas nuestras tareas de extraccion —CasiMedicos-Arg, DisTEMIST, SympTEMIST,
DrugTEMIST— preguntan "¿encuentras los hallazgos?". Ninguna pregunta "¿esta
AFIRMADO o NEGADO?". Un modelo que saca `signos deficitarios` de
`no signos deficitarios` esta seguro y equivocado exactamente de la forma que
hace peligrosa una herramienta clinica.

Ademas engancha con el hallazgo de calibracion (§23): alli el SFT volvio a los
modelos sobreconfiados en SUS PROPIAS respuestas; aqui se mira si tambien
dejaron de registrar la duda DEL AUTOR (`dudoso`, `posible`).

    29682 frases · 608 ficheros · CC-BY-SA 3.0 · Vicomtech/NUBes
    10574 relaciones Scope · 9189 DISO · marcadores Neg 9431 / Uncert 2556+

EL FORMATO, Y LAS DOS TRAMPAS
BRAT standoff: `.txt` con una frase por linea y `.ann` con offsets de CARACTER
sobre el fichero entero (no sobre la linea). Hay que mapear offset -> linea.

    T3   DISO 85 101        Lassegue derecho
    T4   UncertLexMarker 102 108   dudoso
    R2   Scope Arg1:T4 Arg2:T3

Trampa 1 — LA HERENCIA POR `Phrase`. El alcance apunta a un DISO directamente
solo en 1404 de 2948 casos; en 1122 apunta a un `Phrase` que CONTIENE los DISO.
Si no se propaga la negacion del Phrase a los DISO de dentro, se pierde el 38%
de los negados y el oro queda mal.

Trampa 2 — `NegMorMarker` (972 casos) NUNCA aparece como Arg1: es negacion
morfologica (`afebril`, `asintomatico`), va dentro de la palabra y no tiene
relacion de alcance. No se puede puntuar como scope y se deja fuera.

Trampa 3 — NUBES NO ANOTA LOS HALLAZGOS AFIRMADOS. Solo anota lo que cae bajo
un marcador. En "Refiere mareo , sensacion de debilidad , sin disnea" la unica
entidad anotada es `disnea`: `mareo` no existe en el oro aunque sea un hallazgo
clinico perfectamente real. Medido: 8271 negados, 2349 inciertos, 1 afirmado.

Eso descarta la tarea obvia ("clasifica cada hallazgo en afirmado/negado/
incierto"): el modelo listaria `mareo` como afirmado y contaria como falso
positivo teniendo razon. La tarea que el oro SI soporta es extraer los NEGADOS
y los INCIERTOS, y ya. Un hallazgo que el modelo declare negado y no este en el
oro negado es un error real: o no es un hallazgo, o no esta negado.

EL MUESTREO
Se incluyen frases SIN ninguna anotacion como distractores. Para esas el oro es
vacio, asi que cualquier extraccion es un falso positivo: miden directamente si
el modelo se dispara de mas, que es la otra mitad del fenomeno.

Uso:
  git clone --depth 1 https://github.com/Vicomtech/NUBes-negation-uncertainty-biomedical-corpus
  python3 tools/preparar_nubes.py --raiz <ruta>/NUBes --salida data/nubes_eval.json
"""
import argparse
import collections
import glob
import json
import os
import random
import re
import unicodedata

# lo que el modelo tiene que sacar: hallazgos clinicos.
EVENTOS = {"DISO", "PROC", "SUBS"}
# lo que induce el alcance
MARCA_NEG = {"NegSynMarker", "NegLexMarker"}
MARCA_UNC = {"UncertLexMarker", "UncertSynMarker"}
# contenedores que heredan su estado a los eventos de dentro
CONTENEDOR = {"Phrase", "CoordItem", "OTHER", "BODY"}


def norm(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9ñ ]+", " ", t)).strip()


def parse_ann(ruta_ann, ruta_txt):
    """Devuelve [(frase, [(texto_evento, estado), ...]), ...] de un par .txt/.ann."""
    texto = open(ruta_txt, encoding="utf-8").read()
    # offsets de inicio de cada linea, para mapear offset absoluto -> frase
    lineas, ini = [], 0
    for ln in texto.split("\n"):
        lineas.append((ini, ini + len(ln), ln))
        ini += len(ln) + 1

    T, R = {}, []
    if os.path.exists(ruta_ann):
        for l in open(ruta_ann, encoding="utf-8"):
            c = l.rstrip("\n").split("\t")
            if l.startswith("T") and len(c) >= 3:
                p = c[1].split()
                tipo = p[0]
                # spans discontinuos vienen como "ini fin;ini fin"
                trozos = " ".join(p[1:]).split(";")
                a = int(trozos[0].split()[0])
                b = int(trozos[-1].split()[-1])
                T[c[0]] = {"tipo": tipo, "a": a, "b": b, "txt": c[2]}
            elif l.startswith("R") and len(c) >= 2:
                p = c[1].split()
                if p[0] not in ("Scope", "DiscScope"):
                    continue
                d = dict(x.split(":", 1) for x in p[1:] if ":" in x)
                if "Arg1" in d and "Arg2" in d:
                    R.append((d["Arg1"], d["Arg2"]))

    # estado de cada anotacion alcanzada por un marcador
    estado = {}
    for a1, a2 in R:
        m, obj = T.get(a1), T.get(a2)
        if not m or not obj:
            continue
        if m["tipo"] in MARCA_NEG:
            estado[a2] = "negado"
        elif m["tipo"] in MARCA_UNC:
            # la negacion manda sobre la incertidumbre si concurren
            estado.setdefault(a2, "incierto")
    # NUBes no anota los hallazgos afirmados (ver Trampa 3), asi que un evento
    # sin estado NO es "afirmado": simplemente no esta anotado. Se descarta.

    # HERENCIA: un contenedor alcanzado propaga su estado a los eventos que
    # caen dentro de sus offsets. Sin esto se pierde el 38% de los negados.
    for tid, est in list(estado.items()):
        cont = T.get(tid)
        if not cont or cont["tipo"] not in CONTENEDOR:
            continue
        for oid, o in T.items():
            if o["tipo"] in EVENTOS and cont["a"] <= o["a"] and o["b"] <= cont["b"]:
                if estado.get(oid) != "negado":
                    estado[oid] = est

    salida = []
    for a, b, ln in lineas:
        if not ln.strip():
            continue
        evs = []
        for tid, o in T.items():
            if o["tipo"] not in EVENTOS:
                continue
            if not (a <= o["a"] and o["b"] <= b):
                continue
            if tid not in estado:
                continue
            t = norm(o["txt"])
            if t:
                evs.append((t, estado[tid]))
        # deduplicado por forma: al modelo se le pide cada hallazgo una vez, y
        # si la misma forma aparece negada y afirmada se queda con `negado`
        # (el caso clinicamente critico)
        mejor = {}
        for t, e in evs:
            if mejor.get(t) != "negado":
                mejor[t] = e
        salida.append((ln.strip(), sorted(mejor.items())))
    return salida


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", required=True, help="carpeta NUBes/ del repo clonado")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--balance", default="600,400,500",
                    help="n_negadas,n_inciertas,n_limpias. Las limpias miden si "
                         "el modelo se dispara de mas; incluirlas en la "
                         "proporcion natural (70%%) gastaria el presupuesto en "
                         "frases sin fenomeno que medir.")
    ap.add_argument("--min_eventos", type=int, default=0,
                    help="0 conserva las frases sin anotacion, que son los "
                         "distractores: oro vacio, cualquier extraccion es FP")
    ap.add_argument("--semilla", type=int, default=42)
    args = ap.parse_args()

    pares = []
    for ann in sorted(glob.glob(os.path.join(args.raiz, "SAMPLE-*", "*.ann"))):
        txt = ann[:-4] + ".txt"
        if os.path.exists(txt):
            pares.append((ann, txt))
    print(f">>> {len(pares)} ficheros")

    frases = []
    for ann, txt in pares:
        base = os.path.basename(txt)[:-4]
        for i, (fr, evs) in enumerate(parse_ann(ann, txt)):
            if len(evs) < args.min_eventos:
                continue
            if len(fr.split()) < 4:      # fragmentos de una o dos palabras
                continue
            ests = {e for _, e in evs}
            frases.append({"id": f"{base}_{i}", "frase": fr,
                           "eventos": [{"texto": t, "estado": e} for t, e in evs],
                           "tiene_negado": "negado" in ests,
                           "tiene_incierto": "incierto" in ests})

    tot = collections.Counter()
    for f in frases:
        for e in f["eventos"]:
            tot[e["estado"]] += 1
    print(f">>> {len(frases)} frases")
    print(f"    hallazgos por estado: {dict(tot.most_common())}")

    n_neg, n_unc, n_lim = (int(x) for x in args.balance.split(","))
    rng = random.Random(args.semilla)
    neg = [f for f in frases if f["tiene_negado"]]
    unc = [f for f in frases if f["tiene_incierto"] and not f["tiene_negado"]]
    lim = [f for f in frases if not f["tiene_negado"] and not f["tiene_incierto"]]
    print(f"    disponibles: negadas={len(neg)} inciertas={len(unc)} limpias={len(lim)}")
    for g in (neg, unc, lim):
        rng.shuffle(g)
    sel = neg[:n_neg] + unc[:n_unc] + lim[:n_lim]
    rng.shuffle(sel)

    d = collections.Counter()
    for f in sel:
        for e in f["eventos"]:
            d[e["estado"]] += 1
    print(f"\n  {len(sel)} frases seleccionadas · hallazgos: {dict(d.most_common())}")
    os.makedirs(os.path.dirname(args.salida) or ".", exist_ok=True)
    json.dump(sel, open(args.salida, "w"), ensure_ascii=False, indent=1)
    print(f"  -> {args.salida}")


if __name__ == "__main__":
    main()
