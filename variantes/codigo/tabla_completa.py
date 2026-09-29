#!/usr/bin/env python3
"""
tabla_completa.py — UN fichero con las 1229 preguntas y qué hace cada modelo.
=============================================================================
Pregunta completa (enunciado + las 5 alternativas + la clave) junto a lo que
respondio el base y cada modelo SFT, con una columna `categoria` que parte el
set en cuatro grupos disjuntos:

  GANA_SFT       el base falla y algun SFT acierta  -> lo que el SFT aporta
  PIERDE_SFT     el base acierta y algun SFT falla  -> lo que el SFT rompe
  FALLAN_TODOS   no acierta ninguno                 -> hueco real, o clave mala
  ACIERTAN_TODOS aciertan todos                     -> no informa del SFT

La partición es exhaustiva y sin solapes: si el base falla, la pregunta cae en
GANA_SFT o FALLAN_TODOS; si acierta, en PIERDE_SFT o ACIERTAN_TODOS.

Salida en CSV con las alternativas en columnas separadas (`opcion_a`..`opcion_e`)
para poder filtrar y ordenar en una hoja de calculo. Se escribe con BOM
(utf-8-sig) porque si no Excel destroza los acentos.

`n_cond_falla_base` cuenta en cuantas de las 6 condiciones falla el base ese
item: 1/6 sugiere ruido de decodificacion, 6/6 sugiere revisar la clave.

Uso:
  python3 tools/tabla_completa.py
  python3 tools/tabla_completa.py --cond noto --salida revision/tabla_noto.csv
"""
import argparse
import collections
import csv
import json
import os

MODELOS = [("base", "vllm_base"),
           ("full", "vllm_v5_full_ep3"),
           ("top25", "vllm_v5_top25_ep2")]
SFT = ["full", "top25"]
CONDS = ["original", "shuffle", "paraphrase", "noto",
         "noto_distractor", "counterfactual"]


def leer(p):
    if not os.path.isfile(p):
        return {}
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p) if l.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="original")
    ap.add_argument("--dir", default="eval_out/vllm")
    ap.add_argument("--mcq_dir", default="prompts")
    ap.add_argument("--salida", default=None)
    ap.add_argument("--solo_informativas", action="store_true",
                    help="excluye ACIERTAN_TODOS")
    args = ap.parse_args()
    salida = args.salida or f"revision/tabla_{args.cond}.csv"

    R = {m: leer(f"{args.dir}/{p}__{args.cond}.jsonl") for m, p in MODELOS}
    faltan = [m for m, _ in MODELOS if not R[m]]
    if faltan:
        raise SystemExit(f"✗ sin resultados para: {', '.join(faltan)}")
    MCQ = {q["question_id"]: q
           for q in json.load(open(f"{args.mcq_dir}/mcq_{args.cond}.json"))}

    # en cuantas condiciones falla el base cada item (por parent_numero)
    falla_cond = collections.defaultdict(set)
    for c in CONDS:
        r = leer(f"{args.dir}/vllm_base__{c}.jsonl")
        f_mcq = f"{args.mcq_dir}/mcq_{c}.json"
        if not r or not os.path.isfile(f_mcq):
            continue
        m = {q["question_id"]: q for q in json.load(open(f_mcq))}
        for qid, fila in r.items():
            if not fila["ok"] and qid in m:
                falla_cond[m[qid]["parent_numero"]].add(c)

    qids = sorted(set.intersection(*(set(R[m]) for m, _ in MODELOS)))
    filas = []
    for qid in qids:
        q = MCQ.get(qid, {})
        ops = q.get("options") or {}
        base_ok = R["base"][qid]["ok"]
        sft_ok = {m: R[m][qid]["ok"] for m in SFT}
        if base_ok:
            cat = "PIERDE_SFT" if not all(sft_ok.values()) else "ACIERTAN_TODOS"
        else:
            cat = "GANA_SFT" if any(sft_ok.values()) else "FALLAN_TODOS"
        corr = R["base"][qid]["correct"]
        fila = {
            "qid": qid,
            "parent_numero": q.get("parent_numero", ""),
            "especialidad": q.get("especialidad", ""),
            "categoria": cat,
            "enunciado": q.get("stem", ""),
        }
        for l in "abcde":
            fila[f"opcion_{l}"] = ops.get(l, "")
        fila["correcta"] = corr
        fila["texto_correcta"] = ops.get(corr, "")
        for m, _ in MODELOS:
            f = R[m][qid]
            fila[f"{m}_pred"] = f["pred_elicit"]
            fila[f"{m}_ok"] = int(bool(f["ok"]))
            fila[f"{m}_texto_pred"] = ops.get(f["pred_elicit"], "")
            fila[f"{m}_confianza"] = f.get("confidence")
        fila["n_cond_falla_base"] = len(falla_cond.get(q.get("parent_numero"), ()))
        fila["cond_falla_base"] = ";".join(sorted(falla_cond.get(q.get("parent_numero"), ())))
        filas.append(fila)

    if args.solo_informativas:
        filas = [f for f in filas if f["categoria"] != "ACIERTAN_TODOS"]

    os.makedirs(os.path.dirname(salida) or ".", exist_ok=True)
    with open(salida, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)

    cnt = collections.Counter(f["categoria"] for f in filas)
    n = len(filas)
    print(f">>> {n} preguntas · condicion `{args.cond}` -> {salida}\n")
    for c in ["GANA_SFT", "PIERDE_SFT", "FALLAN_TODOS", "ACIERTAN_TODOS"]:
        if cnt[c]:
            print(f"  {c:16s} {cnt[c]:5d}  ({cnt[c]/n:5.1%})")
    print(f"\n  balance neto del SFT: {cnt['GANA_SFT']-cnt['PIERDE_SFT']:+d} "
          f"({cnt['GANA_SFT']} ganadas − {cnt['PIERDE_SFT']} perdidas)")

    print("\n  desglose por modelo dentro de cada categoria:")
    for c in ["GANA_SFT", "PIERDE_SFT"]:
        sub = [f for f in filas if f["categoria"] == c]
        if not sub:
            continue
        det = collections.Counter(
            tuple(f[f"{m}_ok"] for m in SFT) for f in sub)
        print(f"    {c}:")
        for k, v in sorted(det.items(), key=lambda x: -x[1]):
            quien = ", ".join(f"{m}={'ok' if o else 'falla'}" for m, o in zip(SFT, k))
            print(f"      {v:5d}  {quien}")


if __name__ == "__main__":
    main()
