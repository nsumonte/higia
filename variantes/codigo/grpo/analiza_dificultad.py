#!/usr/bin/env python3
"""
analiza_dificultad.py — ¿el pool es facil, o el modelo memorizo una fuente?
============================================================================
Son dos diagnosticos distintos con soluciones OPUESTAS, y el numero agregado
no los separa:

  · Si el modelo acierta parejo en todas las fuentes, el pool es facil y la
    respuesta es meter preguntas mas dificiles.
  · Si acierta mucho mas en HEAD-QA que en el resto, no es dificultad: es que
    `control` se entreno on-policy sobre prompts que INCLUYEN HEAD-QA, y la
    respuesta es bajar el peso de esa fuente, no buscar preguntas mas duras.

HEAD-QA son 12 348 de los 22 866 items del catalogo (54 %), asi que si esta
memorizada arrastra la media entera y el filtro de dificultad la recortaria
sola — pero conviene saberlo, porque cambia que se hace con el resto.

Se compara ademas contra el BASE cuando hay cache de ancla: el base NO vio
HEAD-QA en ningun SFT, asi que la diferencia (control - base) por fuente es la
medida limpia de cuanto se llevo el entrenamiento de cada una.

Uso:
  python3 grpo/analiza_dificultad.py --dificultad /data/grpo/dificultad_control.jsonl
  python3 grpo/analiza_dificultad.py --dificultad ... --ancla /data/grpo/base_letras.jsonl
"""
import argparse
import collections
import json
import math
import os


def carga(ruta):
    d = {}
    for ln in open(ruta, encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        lp = r.get("logprobs") or {}
        if not lp:
            continue
        top = max(lp, key=lp.get)
        d[r["id"]] = {"top": top, "conf": math.exp(lp[top]),
                      "correct": r.get("correct")}
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("Uso:")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dificultad", required=True,
                    help="cache del CHECKPOINT DE PARTIDA sobre el catalogo")
    ap.add_argument("--catalogo", default="/data/grpo/catalogo.jsonl")
    ap.add_argument("--ancla", default=None,
                    help="cache del BASE, si existe: da la comparacion limpia")
    ap.add_argument("--max_conf", type=float, default=0.90)
    args = ap.parse_args()

    for f in (args.dificultad, args.catalogo):
        if not os.path.exists(f):
            raise SystemExit(f"✗ no existe {f}")

    dif = carga(args.dificultad)
    base = carga(args.ancla) if args.ancla and os.path.exists(args.ancla) else {}
    cat = {}
    for ln in open(args.catalogo, encoding="utf-8"):
        if ln.strip():
            r = json.loads(ln)
            cat[r["id"]] = r

    por = collections.defaultdict(lambda: {"n": 0, "ok": 0, "triv": 0,
                                           "b_n": 0, "b_ok": 0, "conf": []})
    for pid, r in cat.items():
        d = dif.get(pid)
        if not d:
            continue
        s = por[r["source"]]
        s["n"] += 1
        acierta = d["top"] == r["correct"]
        s["ok"] += acierta
        s["conf"].append(d["conf"])
        if acierta and d["conf"] >= args.max_conf:
            s["triv"] += 1
        b = base.get(pid)
        if b:
            s["b_n"] += 1
            s["b_ok"] += (b["top"] == r["correct"])

    print("=" * 88)
    print("DIFICULTAD POR FUENTE · elicitacion directa (sin CoT)")
    print("=" * 88)
    hay_base = any(v["b_n"] for v in por.values())
    cab = f"{'fuente':18s} {'n':>6s} {'acc':>7s} {'conf med':>9s} {'triviales':>10s}"
    if hay_base:
        cab += f" {'acc base':>9s} {'delta':>8s}"
    print(cab)
    print("-" * 88)
    tot = collections.Counter()
    for src, v in sorted(por.items(), key=lambda x: -x[1]["n"]):
        acc = v["ok"] / v["n"]
        cm = sum(v["conf"]) / len(v["conf"])
        lin = (f"{src:18s} {v['n']:6d} {acc:7.4f} {cm:9.3f} "
               f"{v['triv']:6d} {v['triv']/v['n']:5.1%}")
        if hay_base and v["b_n"]:
            b = v["b_ok"] / v["b_n"]
            lin += f" {b:9.4f} {acc-b:+8.4f}"
        print(lin)
        for k in ("n", "ok", "triv"):
            tot[k] += v[k]
    print("-" * 88)
    print(f"{'TOTAL':18s} {tot['n']:6d} {tot['ok']/tot['n']:7.4f} "
          f"{'':9s} {tot['triv']:6d} {tot['triv']/tot['n']:5.1%}")

    # --- el diagnostico -----------------------------------------------------
    accs = {s: v["ok"] / v["n"] for s, v in por.items() if v["n"] >= 200}
    if len(accs) >= 2:
        hq = accs.get("headqa")
        otras = [a for s, a in accs.items() if s != "headqa"]
        med_otras = sorted(otras)[len(otras) // 2]
        print()
        if hq is not None:
            brecha = hq - med_otras
            print(f"  HEAD-QA {hq:.4f}  ·  mediana del resto {med_otras:.4f}"
                  f"  ·  brecha {brecha:+.4f}")
            if brecha > 0.08:
                print("\n  >> DIAGNOSTICO: no es (solo) que el pool sea facil.")
                print("     `control` se entreno on-policy sobre prompts que")
                print("     INCLUYEN HEAD-QA, y se le nota. La respuesta no es")
                print("     buscar preguntas mas duras sino BAJAR EL PESO DE")
                print("     HEAD-QA en el pool: son 54 % del catalogo y arrastran")
                print("     la media entera.")
            else:
                print("\n  >> DIAGNOSTICO: el modelo rinde parejo entre fuentes.")
                print("     No hay firma de memorizacion de HEAD-QA; el pool es")
                print("     genuinamente facil para el, y la respuesta es el")
                print("     filtro de dificultad + las fuentes duras.")
        peor = min(accs, key=accs.get)
        print(f"\n  fuente mas dificil: {peor} ({accs[peor]:.4f})")
    print()


if __name__ == "__main__":
    main()
