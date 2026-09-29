#!/usr/bin/env python3
"""
preparar_perumedqa.py — PeruMedQA al esquema del pipeline, con split temporal.
==============================================================================
POR QUE ESTE DATASET
Es el unico material de entrenamiento que tenemos en el dominio del test.
Hasta ahora entrenabamos con HEAD-QA/CasiMedicos (MIR español) y MCQ sinteticos
generados desde abstracts, y mediamos en EUNACOM: la ganancia tenia que
transferir entre dominios y empiricamente no lo hizo (v5 0.865, v7 0.869 contra
0.880 del base). Peru -> Chile es un salto mucho menor: examen real de
residencia, español latinoamericano, mismo formato de 5 alternativas.

    8380 preguntas · 12 especialidades · 2018-2025 · Apache-2.0
    clave casi plana: A=1774 B=1854 C=1914 D=1923 E=915
    solape literal con EUNACOM: 0
    duplicados internos: 484

SPLIT TEMPORAL, NO ALEATORIO
Los años permiten separar entrenamiento (2018-2023) de test (2024-2025) sin
riesgo de fuga: una pregunta de 2024 no puede haber inspirado una de 2019. Un
split aleatorio dejaria preguntas del mismo examen a ambos lados. Es ademas el
unico test in-domain que no es EUNACOM.

EL PROBLEMA DE "NINGUNA DE LAS ANTERIORES"
    con NOTA como opcion:        4004  (47.8%)
    ...y NOTA es la CORRECTA en:    1

La mitad de las preguntas usan NOTA como distractor y practicamente nunca es la
respuesta. Entrenar con esto tal cual refuerza 4000 veces "NOTA nunca es
correcta", que es el sesgo que los 800 items NOTA-positivos intentan corregir:
quedarian ahogados 5 a 1. `--max_nota_distractor` limita cuantos entran.

Tambien reencuadra el hallazgo del `noto`: los examenes REALES usan NOTA como
distractor, asi que la reticencia del modelo esta calibrada con la realidad. La
condicion `noto` es un test de estres sintetico, no un reflejo del dominio.

BARAJADO
E esta infrarrepresentada (10.9% frente al 20% de las demas) porque suele ser el
slot de NOTA. Se rebaraja por item para que ninguna posicion tenga prior.

Uso:
  python3 tools/preparar_perumedqa.py --csv <ruta> --salida_train data/mcq_peru_train.json \\
      --salida_test data/mcq_peru_test.json
"""
import argparse
import collections
import json
import random
import re
import unicodedata

LETRAS = "abcde"


def norm(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9ñ ]+', ' ', t)).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--salida_train", required=True)
    ap.add_argument("--salida_test", required=True)
    ap.add_argument("--anios_train", default="2018,2019,2020")
    ap.add_argument("--anios_test", default="2022")
    ap.add_argument("--anios_excluir", default="2023,2024,2025",
                    help="EL FORMATO DEL EXAMEN CAMBIO EN 2023: desde entonces "
                         "el 100%% de las preguntas lleva 'Ninguna de las "
                         "anteriores' como quinta opcion, y es la correcta 0 "
                         "veces. Antes de 2023 la llevaba el 0.1%%. EUNACOM "
                         "tiene 5 opciones reales y NOTA solo en el 0.3%%, o sea "
                         "que coincide con el formato PRE-2023. Entrenar con "
                         "2023+ enseñaria que una de las cinco opciones esta "
                         "siempre ocupada y nunca es correcta, que no es el "
                         "formato del test.")
    ap.add_argument("--max_nota_distractor", type=int, default=1200,
                    help="tope de items de entrenamiento con NOTA como "
                         "distractor. Sin tope entran 4004 y ahogan a los "
                         "NOTA-positivos que se generaron aparte.")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--no_barajar", action="store_true")
    args = ap.parse_args()

    import pandas as pd
    d = pd.read_csv(args.csv)
    print(f">>> {len(d)} filas")

    vistos, filas = set(), []
    saltados = collections.Counter()
    for i, r in d.iterrows():
        ops = {l: str(r[f"option_{l.upper()}"]).strip() for l in LETRAS}
        if any(not v or v.lower() == "nan" for v in ops.values()):
            saltados["opcion_vacia"] += 1
            continue
        corr = str(r["correct_answer"]).strip().upper()
        if corr not in "ABCDE":
            saltados["clave_invalida"] += 1
            continue
        k = norm(r["questions"])[:200]
        if k in vistos:
            saltados["duplicado"] += 1
            continue
        vistos.add(k)
        filas.append((i, r, ops, corr.lower()))
    for k, v in saltados.most_common():
        print(f"    saltados por {k}: {v}")

    TRAIN = {int(x) for x in args.anios_train.split(",") if x.strip()}
    TEST = {int(x) for x in args.anios_test.split(",") if x.strip()}
    EXCL = {int(x) for x in args.anios_excluir.split(",") if x.strip()}
    print(f">>> train={sorted(TRAIN)}  test={sorted(TEST)}  excluidos={sorted(EXCL)}")
    out_tr, out_te = [], []
    dist = {"train": collections.Counter(), "test": collections.Counter()}
    n_nota_tr = 0
    rng = random.Random(args.semilla)
    for i, r, ops, corr in filas:
        anio = int(r["year"])
        if anio in EXCL:
            saltados["año_excluido_formato_2023"] += 1
            continue
        if anio in TEST:
            es_test = True
        elif anio in TRAIN:
            es_test = False
        else:
            saltados["año_no_asignado"] += 1
            continue
        tiene_nota = any("ningun" in v.lower() for v in ops.values())
        nota_es_correcta = "ningun" in ops[corr].lower()
        # el tope solo aplica al TRAIN y solo a NOTA-como-distractor: los
        # NOTA-correctos son justo lo escaso y valioso, y el test se deja
        # intacto para que refleje la distribucion real del examen
        if not es_test and tiene_nota and not nota_es_correcta:
            if n_nota_tr >= args.max_nota_distractor:
                saltados["tope_nota_distractor"] += 1
                continue
            n_nota_tr += 1

        claves = list(LETRAS)
        if not args.no_barajar:
            rng2 = random.Random(args.semilla * 100003 + int(i))
            rng2.shuffle(claves)
        nuevas, nueva_corr = {}, None
        for j, viejo in enumerate(claves):
            nuevas[LETRAS[j]] = ops[viejo]
            if viejo == corr:
                nueva_corr = LETRAS[j]

        item = {
            "id": f"peru_{r['year']}_{i}",
            "fuente": "perumedqa",
            "stem": str(r["questions"]).strip(),
            "options": nuevas,
            "correct": nueva_corr,
            "explicacion": "",
            "meta": {"year": int(r["year"]), "prueba": str(r["source_file"]),
                     "tiene_nota": tiene_nota, "nota_es_correcta": nota_es_correcta},
        }
        (out_te if es_test else out_tr).append(item)
        dist["test" if es_test else "train"][nueva_corr] += 1

    for nom, o, dd, ruta in [("TRAIN", out_tr, dist["train"], args.salida_train),
                             ("TEST ", out_te, dist["test"], args.salida_test)]:
        n = sum(dd.values()) or 1
        anios = sorted({x["meta"]["year"] for x in o})
        nn = sum(1 for x in o if x["meta"]["tiene_nota"])
        print(f"\n  {nom} {len(o):5d} items · años {anios[0]}-{anios[-1]}")
        print(f"        clave: " + "  ".join(f"{k}={dd[k]} ({dd[k]/n:.0%})" for k in LETRAS))
        print(f"        con NOTA como opcion: {nn} ({nn/max(1,len(o)):.1%})")
        json.dump(o, open(ruta, "w"), ensure_ascii=False, indent=1)
        print(f"        -> {ruta}")
    if saltados["tope_nota_distractor"]:
        print(f"\n  ({saltados['tope_nota_distractor']} items de train excluidos por "
              f"el tope de NOTA-distractor)")
    print("\n  SIGUIENTE: python3 tools/contaminacion.py --mcq " + args.salida_train)


if __name__ == "__main__":
    main()
