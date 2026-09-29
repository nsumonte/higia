#!/usr/bin/env python3
"""
fallos_base.py — extrae las preguntas que el modelo BASE falla, con contexto.
=============================================================================
Para revision clinica y analisis de error. Cada fila trae la pregunta completa,
lo que el base respondio y con cuanta confianza, su razonamiento entero, y si
los modelos SFT la aciertan — que es lo que distingue "el base no sabe" de "el
base falla y el SFT lo arregla".

Tres salidas:
  <prefijo>.jsonl   una fila por pregunta fallada, con todo (incluido el CoT)
  <prefijo>.csv     lo mismo sin el CoT, para abrir en una hoja de calculo
  <prefijo>.md      legible, ordenado por especialidad, para revisar a mano

La columna `n_cond_falla` cuenta en cuantas de las 6 condiciones la falla el
base. Un item que falla en las 6 es sospechoso de tener la clave mal; uno que
solo falla en `original` puede ser ruido de decodificacion.

Uso:
  python3 tools/fallos_base.py
  python3 tools/fallos_base.py --cond noto --prefijo revision/base_falla_noto
"""
import argparse
import collections
import csv
import json
import os

MODELOS = {"base": "vllm_base",
           "v5_full_ep3": "vllm_v5_full_ep3",
           "v5_top25_ep2": "vllm_v5_top25_ep2"}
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
    ap.add_argument("--prefijo", default=None)
    args = ap.parse_args()
    pref = args.prefijo or f"revision/base_falla_{args.cond}"

    R = {m: leer(f"{args.dir}/{p}__{args.cond}.jsonl") for m, p in MODELOS.items()}
    if not R["base"]:
        raise SystemExit(f"✗ falta {args.dir}/{MODELOS['base']}__{args.cond}.jsonl")
    MCQ = {q["question_id"]: q
           for q in json.load(open(f"{args.mcq_dir}/mcq_{args.cond}.json"))}

    # en cuantas condiciones falla el base cada pregunta (por parent_numero,
    # que es lo que hace comparables las variantes entre si)
    falla_cond = collections.defaultdict(list)
    for c in CONDS:
        r = leer(f"{args.dir}/{MODELOS['base']}__{c}.jsonl")
        m = {q["question_id"]: q for q in
             json.load(open(f"{args.mcq_dir}/mcq_{c}.json"))} if os.path.isfile(
                 f"{args.mcq_dir}/mcq_{c}.json") else {}
        for qid, fila in r.items():
            if not fila["ok"] and qid in m:
                falla_cond[m[qid]["parent_numero"]].append(c)

    fallos = [qid for qid, f in R["base"].items() if not f["ok"]]
    fallos.sort(key=lambda q: (MCQ.get(q, {}).get("especialidad", ""), q))
    n = len(R["base"])
    print(f">>> base falla {len(fallos)} de {n} en `{args.cond}` "
          f"({len(fallos)/n:.1%})")

    filas = []
    for qid in fallos:
        q = MCQ.get(qid, {})
        b = R["base"][qid]
        padre = q.get("parent_numero")
        fila = {
            "qid": qid,
            "parent_numero": padre,
            "especialidad": q.get("especialidad", ""),
            "stem": q.get("stem", ""),
            "options": q.get("options", {}),
            "correcta": b["correct"],
            "texto_correcta": (q.get("options") or {}).get(b["correct"], ""),
            "base_pred": b["pred_elicit"],
            "texto_pred": (q.get("options") or {}).get(b["pred_elicit"], ""),
            "base_confianza": b.get("confidence"),
            "base_scores": b.get("scores"),
            "base_finished": b.get("finished"),
            "base_think_tokens": b.get("think_tokens"),
            "n_cond_falla": len(set(falla_cond.get(padre, []))),
            "cond_falla": sorted(set(falla_cond.get(padre, []))),
            "base_razonamiento": b.get("response", ""),
        }
        for m in MODELOS:
            if m == "base":
                continue
            o = R[m].get(qid)
            fila[f"{m}_ok"] = (o["ok"] if o else None)
            fila[f"{m}_pred"] = (o["pred_elicit"] if o else None)
        filas.append(fila)

    os.makedirs(os.path.dirname(pref) or ".", exist_ok=True)
    with open(pref + ".jsonl", "w") as fh:
        for f in filas:
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")

    cols = [c for c in filas[0] if c not in ("base_razonamiento", "options",
                                             "base_scores", "cond_falla")]
    with open(pref + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for f in filas:
            w.writerow(f)

    with open(pref + ".md", "w") as fh:
        fh.write(f"# Preguntas que el base falla · condicion `{args.cond}`\n\n")
        fh.write(f"{len(fallos)} de {n} ({len(fallos)/n:.1%}). "
                 "`n_cond_falla` = en cuantas de las 6 condiciones falla este "
                 "item; 6/6 es sospechoso de clave erronea.\n\n")
        esp_ant = None
        for f in filas:
            if f["especialidad"] != esp_ant:
                esp_ant = f["especialidad"]
                fh.write(f"\n## {esp_ant or '(sin especialidad)'}\n")
            fh.write(f"\n### {f['qid']}  ·  falla en {f['n_cond_falla']}/6 condiciones\n\n")
            fh.write(f"{f['stem']}\n\n")
            for l, t in (f["options"] or {}).items():
                marcas = []
                if l == f["correcta"]:
                    marcas.append("**CORRECTA**")
                if l == f["base_pred"]:
                    marcas.append("← base")
                fh.write(f"- **{l})** {t} {' '.join(marcas)}\n")
            otros = ", ".join(
                f"{m}={'ok' if f.get(m+'_ok') else f.get(m+'_pred')}"
                for m in MODELOS if m != "base")
            fh.write(f"\nbase respondio **{f['base_pred']}** "
                     f"(confianza {f['base_confianza']}) · {otros}\n")

    print(f"  ✓ {pref}.jsonl   (con el razonamiento completo)")
    print(f"  ✓ {pref}.csv     (para hoja de calculo)")
    print(f"  ✓ {pref}.md      (para revisar a mano)")

    print("\npor especialidad:")
    tot = collections.Counter(q.get("especialidad", "") for q in MCQ.values())
    fal = collections.Counter(f["especialidad"] for f in filas)
    for e, k in fal.most_common():
        print(f"  {e or '(sin)':32s} {k:4d}/{tot[e]:4d}  ({k/tot[e]:5.1%})")

    print("\npor numero de condiciones en que falla el item:")
    for k, v in sorted(collections.Counter(f["n_cond_falla"] for f in filas).items()):
        nota = "  <- sospechosas de clave erronea" if k == 6 else ""
        print(f"  falla en {k}/6 condiciones: {v:4d}{nota}")

    rec = [f for f in filas if f.get("v5_full_ep3_ok") or f.get("v5_top25_ep2_ok")]
    print(f"\nde las {len(filas)} que el base falla, algun SFT acierta {len(rec)} "
          f"({len(rec)/len(filas):.1%})")


if __name__ == "__main__":
    main()
