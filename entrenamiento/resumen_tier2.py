#!/usr/bin/env python
"""Resume el Tier 2: media y desviacion de accuracy por configuracion (n=3 semillas).

Lee los jsonl que deja tools/eval_parallel.sh en ~/higia-uq/eval_out/ y calcula,
para cada configuracion, la media y la desviacion estandar muestral de la accuracy
por elicitacion. Sin dispersion, la diferencia entre el SFT parcial y el completo
es un numero contra otro numero.
"""
import glob
import json
import os
import statistics as st

EVAL = os.path.expanduser("~/higia-uq/eval_out")
CONFIGS = [
    ("SFT completo (v4, 1 epoca)", "t2_full"),
    ("SFT parcial · top 25% capas", "t2_top25"),
]


def acc(path):
    """Accuracy por elicitacion.

    OJO: el campo 'correct' NO es un booleano sino la LETRA correcta ('c'), asi
    que `if r.get("correct")` da siempre True y devuelve 1.0000 para todo. El
    booleano es 'ok'; aqui se compara explicitamente pred_elicit contra correct
    para no depender de como se haya fijado 'ok'.
    """
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not rows:
        return None, 0
    ok = sum(1 for r in rows if r.get("pred_elicit") == r.get("correct"))
    return ok / len(rows), len(rows)


def main():
    print(f"{'configuracion':<30}{'semillas':>10}{'accuracy':>22}")
    print("-" * 62)
    res = {}
    for nombre, pref in CONFIGS:
        vals, ns = [], []
        for f in sorted(glob.glob(os.path.join(EVAL, pref + "_s*.jsonl"))):
            a, n = acc(f)
            if a is not None:
                vals.append(a)
                ns.append(n)
        if not vals:
            print(f"{nombre:<30}{'—':>10}{'(sin datos)':>22}")
            continue
        m = st.mean(vals)
        s = st.stdev(vals) if len(vals) > 1 else 0.0
        res[nombre] = (m, s, vals)
        detalle = ", ".join(f"{v:.4f}" for v in vals)
        print(f"{nombre:<30}{len(vals):>10}{m:>14.4f} ± {s:.4f}")
        print(f"{'':<30}{'':>10}   [{detalle}]  n={ns[0] if ns else 0}")
    if len(res) == 2:
        (m1, s1, _), (m2, s2, _) = res.values()
        d = m2 - m1
        pooled = (s1 ** 2 + s2 ** 2) ** 0.5
        print("-" * 62)
        print(f"  diferencia parcial - completo : {d:+.4f}")
        if pooled > 0:
            print(f"  en unidades de dispersion     : {d / pooled:+.2f} sigma")
        print("\n  Nota: la semilla solo cambia el orden del curriculum y el no-determinismo")
        print("  de GPU; los pesos iniciales son los preentrenados. Es una cota inferior")
        print("  de la variabilidad real.")


if __name__ == "__main__":
    main()
