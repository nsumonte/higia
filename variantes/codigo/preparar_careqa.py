#!/usr/bin/env python3
"""
preparar_careqa.py — CareQA_es al formato del arnés, con barajado y corte temporal.
================================================================================
POR QUE ESTE DATASET, Y POR QUE AHORA
Es el unico benchmark clinico en español que tenemos LIMPIO. Verificado:

    solape literal con HEAD-QA (que SI esta en nuestro corpus):  0 / 6693
    solape literal con EUNACOM (nuestro test principal):         2 / 1214
    solape literal con PeruMedQA-test:                           0 / 1073

Todo lo demas que hemos medido esta comprometido de una forma u otra: EUNACOM es
donde ajustamos todo, HEAD-QA y CasiMedicos estan DENTRO del corpus de
entrenamiento, y MedExpQA es CasiMedicos con otro nombre (mismos 622 casos,
mismo split 434/63/125). CareQA no lo esta.

    5621 preguntas · 2020-2024 · 6 categorias · examenes FSE españoles
    Medicine 857 · Nursing 923 · Pharmacology 969 · Biology 966 ·
    Psychology 962 · Chemistry 944

CUATRO OPCIONES, NO CINCO
CareQA usa op1..op4 y `cop` en 1..4. EUNACOM y PeruMedQA usan cinco. El arnés
deriva las letras del propio item, asi que funciona, pero los numeros NO son
comparables entre datasets: el azar es 25% aqui y 20% alli. Solo tiene sentido
comparar MODELOS dentro de CareQA.

EL CORTE TEMPORAL SALE GRATIS
El campo `year` permite partir 2020-2022 contra 2023-2024 y mirar si la ventaja
del base se mantiene en el material mas reciente, que es la dimension de
generalizacion temporal. No hace falta un dataset aparte: es el mismo, filtrado.

BARAJADO
La clave viene cargada a 3 (1389/1460/1487/1285). Se rebaraja por item con
semilla derivada del indice para que ninguna posicion tenga prior, igual que en
`preparar_perumedqa.py`.

Uso:
  python3 tools/preparar_careqa.py --salida prompts/careqa_original_formatted.json
"""
import argparse
import collections
import json
import random
import re
import unicodedata

LETRAS = "abcd"

PLANTILLA = ("<|im_start|>user\n{stem}\n\nAlternativas:\n{alts}<|im_end|>\n"
             "<|im_start|>assistant\n<think>")


def norm(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9ñ ]+", " ", t)).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", required=True)
    ap.add_argument("--anios", default="",
                    help="coma-separados; vacio = todos. Ej: 2023,2024")
    ap.add_argument("--categorias", default="",
                    help="coma-separadas; vacio = todas. Ej: Medicine,Nursing")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--no_barajar", action="store_true")
    args = ap.parse_args()

    from datasets import load_dataset
    d = load_dataset("HPAI-BSC/CareQA", "CareQA_es")["test"]
    print(f">>> {len(d)} preguntas en CareQA_es")

    ANIOS = {x.strip() for x in args.anios.split(",") if x.strip()}
    CATS = {x.strip() for x in args.categorias.split(",") if x.strip()}

    vistos, out = set(), []
    saltados = collections.Counter()
    dist = collections.Counter()
    for i, r in enumerate(d):
        if ANIOS and str(r["year"]) not in ANIOS:
            saltados["año_filtrado"] += 1
            continue
        if CATS and r["category"] not in CATS:
            saltados["categoria_filtrada"] += 1
            continue
        ops = {l: str(r[f"op{j+1}"]).strip() for j, l in enumerate(LETRAS)}
        if any(not v or v.lower() == "nan" for v in ops.values()):
            saltados["opcion_vacia"] += 1
            continue
        try:
            corr = LETRAS[int(r["cop"]) - 1]
        except Exception:
            saltados["clave_invalida"] += 1
            continue
        k = norm(r["question"])[:200]
        if k in vistos:
            saltados["duplicado"] += 1
            continue
        vistos.add(k)

        claves = list(LETRAS)
        if not args.no_barajar:
            random.Random(args.semilla * 100003 + i).shuffle(claves)
        nuevas, nueva_corr = {}, None
        for j, viejo in enumerate(claves):
            nuevas[LETRAS[j]] = ops[viejo]
            if viejo == corr:
                nueva_corr = LETRAS[j]

        stem = str(r["question"]).strip()
        alts = "\n".join(f"{l}) {nuevas[l]}" for l in LETRAS)
        out.append({
            "question_id": f"careqa_{r['year']}_{i}",
            "parent_numero": str(r.get("unique_id", i)),
            "variant_type": "original",
            "especialidad": r["category"],
            "stem": stem,
            "options": nuevas,
            "correct_letter": nueva_corr,
            "answer_text": nuevas[nueva_corr],
            "format": "original",
            "prompt": PLANTILLA.format(stem=stem, alts=alts),
            "meta": {"year": int(r["year"]), "categoria": r["category"]},
        })
        dist[nueva_corr] += 1

    for k, v in saltados.most_common():
        print(f"    saltados por {k}: {v}")
    n = sum(dist.values()) or 1
    anios = sorted({x["meta"]["year"] for x in out})
    print(f"\n  {len(out)} items · años {anios[0]}-{anios[-1]}")
    print("  clave: " + "  ".join(f"{k}={dist[k]} ({dist[k]/n:.0%})" for k in LETRAS))
    print("  por año: " + "  ".join(
        f"{a}={sum(1 for x in out if x['meta']['year']==a)}" for a in anios))
    json.dump(out, open(args.salida, "w"), ensure_ascii=False, indent=1)
    print(f"  -> {args.salida}")


if __name__ == "__main__":
    main()
