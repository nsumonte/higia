#!/usr/bin/env python3
"""
resumen_variantes.py — análisis apareado de las condiciones de variantes.
=========================================================================
Lee los `eval_out/<modelo>__<condicion>.jsonl` que deja eval_variantes.sh y
produce tres cosas:

1. Accuracy por condición, con la tasa de `finished` y el acuerdo
   elicitación/texto, que es la señal de auditoría del harness.

2. Delta APAREADO contra `original`: se comparan solo las preguntas que
   tienen resultado en ambas condiciones, emparejadas por `parent_numero`.
   Se reporta el test de McNemar sobre los discordantes, que es el que
   corresponde para dos mediciones sobre los mismos sujetos.

3. La tabla 2x2 de NOTA, que es el punto del diseño:

      cae en `noto` + aguanta en `noto_distractor` -> falla al ELIMINAR
      cae en las dos                              -> aversión al string NOTA
      aguanta en `noto` + cae en `noto_distractor`-> atracción a la opción rara

Uso:
  python3 tools/resumen_variantes.py --modelos t2_full t2_top25
  python3 tools/resumen_variantes.py --modelos t2_full --csv resumen.csv
"""
import argparse
import collections
import glob
import json
import math
import os

import rutas


def cargar(modelo, out_dir):
    """Devuelve {condicion: {parent: fila}} para un modelo."""
    datos = {}
    patron = os.path.join(out_dir, f"{modelo}__*.jsonl")
    for ruta in sorted(glob.glob(patron)):
        cond = os.path.basename(ruta).split("__", 1)[1].removesuffix(".jsonl")
        if cond.endswith("_shards"):
            continue
        filas = {}
        with open(ruta) as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                # el qid es el variant_id: EU_0001__noto__0 -> parent por el prefijo
                parent = r["qid"].split("__")[0]
                filas[parent] = r
        if filas:
            datos[cond] = filas
    return datos


def acierto(fila):
    return fila["pred_elicit"] == fila["correct"]


def mcnemar(b, c):
    """p bilateral aproximado sobre los discordantes (corrección de Yates).

    b = aciertos solo en la condición A, c = aciertos solo en la B.
    Con pocos discordantes la aproximación normal no sirve y se devuelve None.
    """
    n = b + c
    if n == 0:
        return 1.0
    if n < 10:
        return None
    chi2 = (abs(b - c) - 1) ** 2 / n
    # p bilateral desde chi2 con 1 gl == 2*(1 - Phi(sqrt(chi2)))
    z = math.sqrt(chi2)
    return math.erfc(z / math.sqrt(2))


def fmt_p(p):
    if p is None:
        return "n<10"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="+", required=True)
    ap.add_argument("--out_dir", default=str(rutas.EVAL_OUT))
    ap.add_argument("--csv", default=None, help="además, volcar la tabla por condición a un CSV")
    args = ap.parse_args()

    filas_csv = []

    for modelo in args.modelos:
        datos = cargar(modelo, args.out_dir)
        if not datos:
            print(f"\n### {modelo}: no hay resultados en {args.out_dir}")
            continue

        print(f"\n{'=' * 78}")
        print(f"### {modelo}")
        print("=" * 78)

        # ---------- 1. por condición ----------
        print(f"\n{'condición':18s} {'n':>6s} {'acc':>8s} {'finished':>9s} {'acuerdo':>8s}")
        print("-" * 54)
        orden = [c for c in rutas.CONDICIONES if c in datos]
        orden += [c for c in datos if c not in orden]
        for cond in orden:
            filas = list(datos[cond].values())
            n = len(filas)
            acc = sum(acierto(f) for f in filas) / n
            fin = sum(1 for f in filas if f.get("finished")) / n
            con_texto = [f for f in filas if f.get("pred_text") is not None]
            ac = (sum(f["pred_text"] == f["pred_elicit"] for f in con_texto) / len(con_texto)
                  if con_texto else float("nan"))
            print(f"{cond:18s} {n:6d} {acc:8.4f} {fin:9.3f} {ac:8.4f}")
            filas_csv.append({"modelo": modelo, "condicion": cond, "n": n,
                              "accuracy": round(acc, 4), "finished": round(fin, 4),
                              "acuerdo_elic_texto": round(ac, 4)})

        # ---------- 2. delta apareado contra original ----------
        if "original" in datos:
            base = datos["original"]
            print(f"\ndelta APAREADO contra `original` (solo preguntas presentes en ambas)")
            print(f"{'condición':18s} {'n par':>6s} {'acc orig':>9s} {'acc cond':>9s} "
                  f"{'delta':>8s} {'solo orig':>10s} {'solo cond':>10s} {'McNemar p':>10s}")
            print("-" * 88)
            for cond in orden:
                if cond == "original":
                    continue
                comunes = sorted(set(base) & set(datos[cond]))
                if not comunes:
                    continue
                a_orig = [acierto(base[p]) for p in comunes]
                a_cond = [acierto(datos[cond][p]) for p in comunes]
                acc_o = sum(a_orig) / len(comunes)
                acc_c = sum(a_cond) / len(comunes)
                solo_o = sum(1 for x, y in zip(a_orig, a_cond) if x and not y)
                solo_c = sum(1 for x, y in zip(a_orig, a_cond) if y and not x)
                p = mcnemar(solo_o, solo_c)
                print(f"{cond:18s} {len(comunes):6d} {acc_o:9.4f} {acc_c:9.4f} "
                      f"{acc_c - acc_o:+8.4f} {solo_o:10d} {solo_c:10d} {fmt_p(p):>10s}")

        # ---------- 3. tabla 2x2 de NOTA ----------
        if "noto" in datos and "noto_distractor" in datos:
            comunes = sorted(set(datos["noto"]) & set(datos["noto_distractor"]))
            tabla = collections.Counter()
            for p in comunes:
                tabla[(acierto(datos["noto"][p]), acierto(datos["noto_distractor"][p]))] += 1
            n = len(comunes)
            print(f"\ntabla NOTA (n={n} preguntas con resultado en ambas condiciones)")
            print(f"{'':34s} {'acierta noto_distractor':>24s} {'falla noto_distractor':>23s}")
            print(f"{'acierta noto':34s} {tabla[(True, True)]:24d} {tabla[(True, False)]:23d}")
            print(f"{'falla noto':34s} {tabla[(False, True)]:24d} {tabla[(False, False)]:23d}")
            print("\nlectura:")
            if n:
                print(f"  falla al ELIMINAR (cae en noto, aguanta el distractor) : "
                      f"{tabla[(False, True)]:5d}  ({tabla[(False, True)] / n:.1%})")
                print(f"  aversión al string NOTA (cae en las dos)               : "
                      f"{tabla[(False, False)]:5d}  ({tabla[(False, False)] / n:.1%})")
                print(f"  atracción a la opción rara (solo cae el distractor)    : "
                      f"{tabla[(True, False)]:5d}  ({tabla[(True, False)] / n:.1%})")
                print(f"  robusto en ambas                                       : "
                      f"{tabla[(True, True)]:5d}  ({tabla[(True, True)] / n:.1%})")

    # ---------- comparación entre modelos ----------
    if len(args.modelos) > 1:
        print(f"\n{'=' * 78}")
        print("### comparación entre modelos (accuracy por condición)")
        print("=" * 78)
        todos = {m: cargar(m, args.out_dir) for m in args.modelos}
        conds = [c for c in rutas.CONDICIONES if any(c in d for d in todos.values())]
        cab = f"{'condición':18s}" + "".join(f"{m:>14s}" for m in args.modelos)
        print("\n" + cab)
        print("-" * len(cab))
        for cond in conds:
            linea = f"{cond:18s}"
            for m in args.modelos:
                filas = todos[m].get(cond)
                if not filas:
                    linea += f"{'—':>14s}"
                else:
                    acc = sum(acierto(f) for f in filas.values()) / len(filas)
                    linea += f"{acc:14.4f}"
            print(linea)

    if args.csv and filas_csv:
        import csv as _csv
        with open(args.csv, "w", newline="") as fh:
            w = _csv.DictWriter(fh, fieldnames=list(filas_csv[0]))
            w.writeheader()
            w.writerows(filas_csv)
        print(f"\n✓ tabla por condición volcada a {args.csv}")


if __name__ == "__main__":
    main()
