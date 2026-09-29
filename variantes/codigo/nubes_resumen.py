#!/usr/bin/env python3
"""
nubes_resumen.py — compara los modelos en NUBes separando alcance de extracción.
================================================================================
Ver `tools/eval_nubes.py` para la tarea. Aqui la comparacion entre modelos.

TRES NUMEROS, Y EL SEGUNDO ES EL QUE IMPORTA

  F1 negado / incierto   extraccion y alcance juntos. Un modelo puede salir mal
                         por no encontrar nada, no por confundir negado con
                         afirmado, asi que solo no basta.
  ACIERTO DE ALCANCE     de los hallazgos que el modelo extrajo Y estan en el
                         oro, ¿que fraccion puso en la clase correcta? Aisla el
                         alcance. Clinicamente es el numero: encontrar `disnea`
                         en `sin disnea` y llamarla negada esta bien; llamarla
                         incierta, no.
  DISPARO EN VACIO       extracciones por frase en las 500 sin anotacion. Mide
                         lo contrario: inventarse negaciones que no estan. Un
                         modelo puede subir el recall disparando a todo, y este
                         numero lo delata.

Bootstrap pareado por frase (misma remuestra para todos los modelos), igual que
en arg_resumen.py y ner_resumen.py.

Uso:
  python3 tools/nubes_resumen.py [--dir eval_out/nubes]
"""
import argparse
import glob
import json
import os
import random


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def f1_macro(datos, nom, ids):
    fs = []
    for cls in ("negado", "incierto"):
        tp = fp = fn = 0
        for i in ids:
            a, b, c = datos[nom][i]["conteos"][cls]
            tp += a; fp += b; fn += c
        fs.append(prf(tp, fp, fn)[2])
    return sum(fs) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="eval_out/nubes")
    ap.add_argument("--n_rep", type=int, default=2000)
    args = ap.parse_args()

    datos = {}
    for f in sorted(glob.glob(os.path.join(args.dir, "*.jsonl"))):
        b = os.path.basename(f)[:-6]
        if "." in b:          # los shards sueltos (.s0, .s1...)
            continue
        datos[b] = {r["id"]: r for r in map(json.loads, open(f))}
    if not datos:
        print(f"  (no hay resultados en {args.dir})")
        return
    nombres = sorted(datos, key=lambda x: (x != "base", x))
    ids = sorted(set.intersection(*(set(d) for d in datos.values())))
    print(f"\n{len(ids)} frases evaluadas en los {len(nombres)} modelos")

    print(f"\n  {'modelo':10s}{'cerró think':>13s}{'JSON ok':>10s}{'tok gen':>10s}")
    for n in nombres:
        rs = [datos[n][i] for i in ids]
        print(f"  {n:10s}{sum(r['cerro_think'] for r in rs):>7d}/{len(rs):<5d}"
              f"{sum(r['json_ok'] for r in rs):>5d}/{len(rs):<4d}"
              f"{sum(r.get('n_tok_gen',0) for r in rs)/max(1,len(rs)):>10.0f}")

    # VISTA DE CAPACIDAD: el base contesta 897/1500 y d03 1466/1500. Sin
    # restringir al subconjunto que TODOS contestaron, la ventaja de F1 de los
    # SFT es en buena parte terminacion, no comprension de la negacion — el
    # mismo confusor que se neutraliza en arg_resumen.py y ner_resumen.py.
    cap = [i for i in ids if all(datos[n][i]["json_ok"] for n in nombres)]
    for titulo, sub, nota in (
            ("DESPLIEGUE", ids, "todas; no contestar = recall 0"),
            ("CAPACIDAD", cap, "solo las que TODOS contestaron")):
        print(f"\n{'='*78}\n  EXTRACCIÓN · {titulo}  ({len(sub)} frases · {nota})"
              f"\n{'='*78}")
        print(f"  {'modelo':10s}{'P-neg':>9s}{'R-neg':>9s}{'F1-neg':>9s}"
              f"{'P-inc':>9s}{'R-inc':>9s}{'F1-inc':>9s}{'macro':>9s}")
        for n in nombres:
            fila, fs = [], []
            for cls in ("negado", "incierto"):
                tp = fp = fn = 0
                for i in sub:
                    a, b, c = datos[n][i]["conteos"][cls]
                    tp += a; fp += b; fn += c
                p, r, f = prf(tp, fp, fn)
                fila += [p, r, f]; fs.append(f)
            print(f"  {n:10s}" + "".join(f"{x:>9.3f}" for x in fila)
                  + f"{sum(fs)/2:>9.3f}")

        print(f"\n  {'modelo':10s}{'acierto de alcance':>22s}"
              f"{'disparo en vacío':>22s}")
        for n in nombres:
            ok = tot = vd = vn = 0
            for i in sub:
                r = datos[n][i]
                a, b = r["alcance"]
                ok += a; tot += b
                if not (r["oro"]["negado"] or r["oro"]["incierto"]):
                    vn += 1
                    vd += len(r["pred"]["negado"]) + len(r["pred"]["incierto"])
            print(f"  {n:10s}{ok}/{tot} = {ok/max(1,tot):.3f}".ljust(34)
                  + f"{vd/max(1,vn):.2f} por frase ({vn} limpias)")

        rng = random.Random(0)
        reps = {n: [] for n in nombres}
        for _ in range(args.n_rep):
            m = [sub[rng.randrange(len(sub))] for _ in range(len(sub))]
            for n in nombres:
                reps[n].append(f1_macro(datos, n, m))
        mejor = max(nombres, key=lambda x: sum(reps[x]) / len(reps[x]))
        print(f"\n  bootstrap pareado, {args.n_rep} réplicas · referencia: {mejor}")
        for n in nombres:
            v = sorted(reps[n])
            lo, hi = v[int(.025 * len(v))], v[int(.975 * len(v))]
            d = [a - b for a, b in zip(reps[n], reps[mejor])]
            p = 2 * min(sum(1 for x in d if x > 0),
                        sum(1 for x in d if x < 0)) / len(d)
            marca = "" if n == mejor else ("  *" if p < 0.05 else "")
            print(f"    {n:10s}IC95 [{lo:.3f}, {hi:.3f}]  "
                  f"dif {sum(d)/len(d):+.3f}  "
                  f"p {'—' if n == mejor else format(min(p,1.0),'.3f')}{marca}")


if __name__ == "__main__":
    main()
