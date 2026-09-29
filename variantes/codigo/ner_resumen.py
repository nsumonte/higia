#!/usr/bin/env python3
"""
ner_resumen.py — junta las corridas de eval_ner_clinico y las compara.
================================================================================
LA PREGUNTA QUE RESPONDE
En CasiMedicos-Arg (§22) d03 gano extrayendo fragmentos, pero sobre textos que
los SFT tenian DENTRO del corpus. Estos tres datasets son notas clinicas reales
que no ha visto nadie. Si d03 gana aqui tambien, la mejora estructural es real;
si no, aquello era familiaridad con el texto.

Tres datasets = tres replicas independientes. Un modelo que gane en los tres es
otra cosa que uno que gane en uno.

Se aplica el mismo tratamiento que en arg_resumen.py:
  DESPLIEGUE — todos los documentos; no contestar cuenta como recall 0
  CAPACIDAD  — solo los que TODOS contestaron; neutraliza la terminacion, que
               el base hace mal y contaminaria la comparacion
y bootstrap PAREADO por documento (misma remuestra para todos los modelos).

Uso:
  python3 tools/ner_resumen.py [--dir eval_out/ner]
"""
import argparse
import collections
import glob
import json
import os
import random


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def f1_sobre(datos, nom, ids):
    tp = fp = fn = 0
    for i in ids:
        a, b, c = datos[nom][i]["exacto"]
        tp += a; fp += b; fn += c
    return prf(tp, fp, fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="eval_out/ner")
    ap.add_argument("--n_rep", type=int, default=2000)
    args = ap.parse_args()

    pords = collections.defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(args.dir, "*__*.jsonl"))):
        b = os.path.basename(f)[:-6]
        modelo, ds = b.split("__", 1)
        try:
            pords[ds][modelo] = {r["id"]: r for r in map(json.loads, open(f))}
        except Exception:
            pass
    if not pords:
        print(f"  (no hay resultados en {args.dir})")
        return

    ganadores = collections.Counter()
    for ds in sorted(pords):
        datos = pords[ds]
        nombres = sorted(datos, key=lambda x: ("base" not in x, x))
        comunes = sorted(set.intersection(*(set(d) for d in datos.values())))
        print(f"\n{'='*76}\n{ds.upper()}  ·  {len(comunes)} documentos\n{'='*76}")
        print(f"  {'modelo':10s}{'cerró think':>13s}{'JSON ok':>10s}"
              f"{'no literal':>12s}{'tok gen':>10s}")
        for n in nombres:
            rs = [datos[n][i] for i in comunes]
            ct = sum(r["cerro_think"] for r in rs)
            jo = sum(r["json_ok"] for r in rs)
            tg = sum(r.get("n_tok_gen", 0) for r in rs) / max(1, len(rs))
            nl = sum(r.get("no_literal", 0) for r in rs)
            print(f"  {n:10s}{ct:>7d}/{len(rs):<5d}{jo:>5d}/{len(rs):<4d}"
                  f"{nl:>12d}{tg:>10.0f}")

        for titulo, ids, nota in (
            ("DESPLIEGUE", comunes, "todos; no contestar = recall 0"),
            ("CAPACIDAD", [i for i in comunes
                           if all(datos[n][i]["json_ok"] for n in nombres)],
             "solo los que todos contestaron")):
            if not ids:
                print(f"\n  {titulo}: sin documentos")
                continue
            print(f"\n  {titulo}  ({len(ids)} docs · {nota})")
            print(f"  {'modelo':10s}{'P':>9s}{'R':>9s}{'F1 exacto':>12s}")
            for n in nombres:
                p, r, f = f1_sobre(datos, n, ids)
                print(f"  {n:10s}{p:>9.3f}{r:>9.3f}{f:>12.3f}")
            if titulo != "CAPACIDAD":
                continue
            # bootstrap pareado: misma remuestra de documentos para todos
            rng = random.Random(0)
            reps = {n: [] for n in nombres}
            for _ in range(args.n_rep):
                m = [ids[rng.randrange(len(ids))] for _ in range(len(ids))]
                for n in nombres:
                    reps[n].append(f1_sobre(datos, n, m)[2])
            mejor = max(nombres, key=lambda x: sum(reps[x]) / len(reps[x]))
            ganadores[mejor] += 1
            print(f"\n  bootstrap pareado, {args.n_rep} réplicas · "
                  f"referencia: {mejor}")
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

    print(f"\n{'='*76}\nVEREDICTO\n{'='*76}")
    print("  gana (vista de capacidad) en: " + "  ".join(
        f"{k}={v}/{len(pords)}" for k, v in ganadores.most_common()))
    print("\n  Un modelo que gane en los tres datasets replica el hallazgo de")
    print("  §22 sobre texto NO contaminado. Uno que gane en uno solo, no.")


if __name__ == "__main__":
    main()
