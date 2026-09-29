#!/usr/bin/env python3
"""
calibracion.py — NLL, ECE y Brier sobre las evaluaciones YA corridas.
================================================================================
POR QUE ESTO NO CUESTA GPU
El arnés de elicitación guarda en cada registro la distribución completa sobre
las letras (`scores`), no solo la predicción. O sea que la calibración de todos
los modelos, en todas las semillas y todos los conjuntos, es recalculable desde
los jsonl que ya están en disco.

QUE AÑADE SOBRE EL ACCURACY
El accuracy dice si acierta. La calibración dice si SABE cuándo acierta, que es
lo que decide si el modelo sirve como apoyo clínico: uno que falla el 12% de las
veces avisando que duda es utilizable; uno que falla el 12% con confianza 0.99
no lo es.

Es además la medida donde el SFT tiene más margen de hacer daño sin que se note
en el accuracy: el fine-tuning sobre respuestas de un profesor tiende a colapsar
la distribución hacia una moda (el modelo aprende a sonar seguro), y eso empeora
NLL/ECE aunque el accuracy no se mueva.

  NLL    −log p(correcta). Penaliza la confianza equivocada sin techo.
  ECE    |confianza − acierto| promediado en 15 bins de confianza equiespaciados.
         Es el desajuste directo: "cuando dice 0.9, ¿acierta el 90%?".
  Brier  error cuadrático sobre el vector one-hot. Descomponible en
         calibración + refinamiento, y a diferencia del ECE no depende del
         binning.

Uso:
  python3 tools/calibracion.py eval_out/vllm/*.jsonl
  python3 tools/calibracion.py --agrupar_semillas eval_out/vllm/*__eu*.jsonl
"""
import argparse
import collections
import glob
import json
import math
import os
import statistics as st

N_BINS = 15


def metricas(rs):
    """NLL, ECE, Brier y accuracy de una lista de registros."""
    nll = brier = 0.0
    bins = [[0, 0.0, 0.0] for _ in range(N_BINS)]  # n, suma_conf, suma_acierto
    n = 0
    for r in rs:
        sc = r.get("scores")
        if not sc:
            continue
        corr = r["correct"]
        # se renormaliza: los scores son de un softmax restringido a las letras
        # y pueden no sumar 1 exactamente
        tot = sum(sc.values()) or 1.0
        p = {k: v / tot for k, v in sc.items()}
        pc = max(p.get(corr, 0.0), 1e-12)
        nll += -math.log(pc)
        brier += sum((v - (1.0 if k == corr else 0.0)) ** 2 for k, v in p.items())
        pred = max(p, key=p.get)
        conf = p[pred]
        b = min(int(conf * N_BINS), N_BINS - 1)
        bins[b][0] += 1
        bins[b][1] += conf
        bins[b][2] += 1.0 if pred == corr else 0.0
        n += 1
    if not n:
        return None
    ece = sum(nb * abs(sc_ / nb - ac / nb) for nb, sc_, ac in bins if nb) / n
    acc = sum(b[2] for b in bins) / n
    return {"n": n, "acc": acc, "nll": nll / n, "ece": ece, "brier": brier / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rutas", nargs="+")
    ap.add_argument("--agrupar_semillas", action="store_true",
                    help="junta euS1..euS5 del mismo modelo y da media ± sd, "
                         "que es la unica forma honesta de comparar: la sd "
                         "entre semillas de barajado es del orden de las "
                         "diferencias entre modelos")
    args = ap.parse_args()

    rutas = [r for pat in args.rutas for r in glob.glob(pat)]
    filas = collections.defaultdict(list)
    for f in sorted(rutas):
        b = os.path.basename(f)[:-6]
        if "." in b or "__" not in b:
            continue
        modelo, conj = b.split("__", 1)
        try:
            rs = [json.loads(l) for l in open(f)]
        except Exception:
            continue
        m = metricas(rs)
        if not m:
            continue
        if args.agrupar_semillas and conj.startswith("eu") and conj[2:].isdigit() is False:
            conj = "EUNACOM"
        filas[(modelo, conj)].append(m)

    print(f"\n  {'modelo':12s}{'conjunto':11s}{'n':>7s}{'acc':>9s}"
          f"{'NLL':>9s}{'ECE':>9s}{'Brier':>9s}")
    print("  " + "-" * 64)
    for (modelo, conj), ms in sorted(filas.items()):
        def agg(k):
            v = [m[k] for m in ms]
            return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0)
        n = sum(m["n"] for m in ms) // len(ms)
        a, sa = agg("acc"); nl, _ = agg("nll"); e, _ = agg("ece"); br, _ = agg("brier")
        suf = f" (n={len(ms)} semillas)" if len(ms) > 1 else ""
        sd = f"±{sa:.4f}" if len(ms) > 1 else ""
        print(f"  {modelo:12s}{conj:11s}{n:>7d}{a:>9.4f}{nl:>9.4f}{e:>9.4f}"
              f"{br:>9.4f}  {sd}{suf}")


if __name__ == "__main__":
    main()
