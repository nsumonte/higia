#!/usr/bin/env python3
"""
particion.py — parte las preguntas por QUIÉN las acierta, y arma el subconjunto
sobre el que tiene sentido evaluar un merge.
==============================================================================
Evaluar un merge sobre las 1229 es caro y sobre todo poco informativo: la
mayoria de las preguntas las aciertan todos los modelos y solo diluyen la
señal. Lo que interesa son cuatro clases:

  REGRESION   el base acierta y algun SFT falla.
              Es el daño que hizo el SFT. Es lo que un merge con el base
              deberia recuperar, y la razon principal para hacer merging.

  GANANCIA    algun SFT acierta y el base falla.
              Es lo que el SFT aporta. Un merge NO puede romper esto; si lo
              rompe, solo se movio por la recta sin ganar nada.

  IMPOSIBLE   fallan todos.
              O son preguntas genuinamente duras, o el item esta malo. Ningun
              merge las va a arreglar, pero conviene mirarlas: en un set con
              1228 counterfactual revisados a mano, un cluster de fallos
              unanimes es sospechoso de clave erronea.

  TODOS_OK    aciertan todos. No informan sobre el merge...
              ...salvo para detectar que el merge las ROMPA. Por eso el
              subconjunto de evaluacion incluye una muestra de control de esta
              clase: sin ella, un merge que gana 5 en REGRESION y pierde 20 en
              la masa facil se veria como una mejora.

Escribe `prompts/<prefijo>_<cond>_formatted.json` filtrando el archivo de
prompts completo, asi que se le pasa al harness como cualquier otro SUBSET.

Uso:
  python3 tools/particion.py \\
      --modelos base=eval_out/base/base_qwen35__original.jsonl \\
                top25=eval_out/top25_3ep_native__original.jsonl \\
                full=eval_out/full_3ep_native__original.jsonl \\
      --referencia base --control 100 --prefijo dificiles
"""
import argparse
import collections
import json
import os


def leer(path):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(path) if l.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="+", required=True, help="etiqueta=ruta.jsonl")
    ap.add_argument("--referencia", default="base",
                    help="etiqueta del modelo sin SFT, contra el que se definen "
                         "regresion y ganancia")
    ap.add_argument("--prompts", default="prompts/preguntas_original_formatted.json")
    ap.add_argument("--prefijo", default="dificiles")
    ap.add_argument("--control", type=int, default=100,
                    help="cuantas TODOS_OK se incluyen como control de daño. "
                         "0 las excluye (no recomendado).")
    ap.add_argument("--cond", default="original")
    ap.add_argument("--no_escribir", action="store_true")
    args = ap.parse_args()

    res, orden = {}, []
    for m in args.modelos:
        et, ruta = m.split("=", 1)
        if not os.path.isfile(ruta):
            raise SystemExit(f"✗ no existe {ruta}")
        res[et] = leer(ruta)
        orden.append(et)
    if args.referencia not in res:
        raise SystemExit(f"✗ --referencia {args.referencia} no esta en --modelos")
    sfts = [e for e in orden if e != args.referencia]
    if not sfts:
        raise SystemExit("✗ hace falta al menos un modelo ademas de la referencia")

    qids = sorted(set.intersection(*(set(r) for r in res.values())))
    print(f">>> {len(qids)} qid en comun entre {', '.join(orden)}")
    for e in orden:
        n = len(res[e])
        print(f"    {e:8s} n={n:5d}  acc(elicit) sobre los comunes = "
              f"{sum(res[e][q]['ok'] for q in qids)/len(qids):.4f}")

    clases = collections.defaultdict(list)
    for q in qids:
        ref = res[args.referencia][q]["ok"]
        s = [res[e][q]["ok"] for e in sfts]
        if ref and not all(s):
            clases["REGRESION"].append(q)
        elif not ref and any(s):
            clases["GANANCIA"].append(q)
        elif not ref and not any(s):
            clases["IMPOSIBLE"].append(q)
        else:
            clases["TODOS_OK"].append(q)

    print(f"\n{'clase':12s} {'n':>5s}  {'%':>6s}   definicion")
    defs = {"REGRESION": f"{args.referencia} acierta, algun SFT falla",
            "GANANCIA": f"{args.referencia} falla, algun SFT acierta",
            "IMPOSIBLE": "fallan todos",
            "TODOS_OK": "aciertan todos"}
    for c in ["REGRESION", "GANANCIA", "IMPOSIBLE", "TODOS_OK"]:
        n = len(clases[c])
        print(f"{c:12s} {n:5d}  {n/len(qids):6.1%}   {defs[c]}")

    # desglose por modelo dentro de REGRESION: ¿es culpa de uno o de los dos?
    if len(sfts) > 1:
        print(f"\ndentro de REGRESION ({len(clases['REGRESION'])}), quien falla:")
        pat = collections.Counter(
            tuple(res[e][q]["ok"] for e in sfts) for q in clases["REGRESION"])
        for k, v in sorted(pat.items(), key=lambda x: -x[1]):
            quien = ", ".join(f"{e}={'ok' if o else 'FALLA'}" for e, o in zip(sfts, k))
            print(f"  {v:5d}  {quien}")

    # el subconjunto de evaluacion
    sel = clases["REGRESION"] + clases["GANANCIA"] + clases["IMPOSIBLE"]
    ctrl = clases["TODOS_OK"][::max(1, len(clases["TODOS_OK"]) // args.control)][:args.control] \
        if args.control else []
    sel = sorted(set(sel) | set(ctrl))
    print(f"\nsubconjunto de evaluacion: {len(sel)} preguntas "
          f"({len(clases['REGRESION'])} regresion + {len(clases['GANANCIA'])} ganancia "
          f"+ {len(clases['IMPOSIBLE'])} imposible + {len(ctrl)} control)")

    etiquetas = {q: c for c in clases for q in clases[c]}
    destino_et = f"eval_out/particion_{args.cond}.json"
    if not args.no_escribir:
        with open(destino_et, "w") as fh:
            json.dump({"clases": {c: clases[c] for c in clases},
                       "control": ctrl, "seleccion": sel,
                       "modelos": {e: m.split("=", 1)[1] for e, m in zip(orden, args.modelos)},
                       "referencia": args.referencia}, fh, indent=2)
        print(f"  ✓ etiquetas -> {destino_et}")

        todos = json.load(open(args.prompts))
        items = [q for q in todos if q["question_id"] in set(sel)]
        if len(items) != len(sel):
            print(f"  ⚠ {len(sel)-len(items)} qid seleccionados no estan en {args.prompts}")
        destino = f"prompts/{args.prefijo}_{args.cond}_formatted.json"
        with open(destino, "w") as fh:
            json.dump(items, fh, ensure_ascii=False, indent=2)
        print(f"  ✓ prompts   -> {destino}   ({len(items)} preguntas)")
        print(f"\n  evaluar un merge:  SUBSET={args.prefijo} RESPONSE_FORMAT=native \\\n"
              f"    CONDICIONES={args.cond} bash tools/eval_variantes.sh <nombre> <ckpt>")


if __name__ == "__main__":
    main()
