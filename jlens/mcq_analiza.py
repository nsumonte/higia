#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Analiza la salida de `mcq_silencioso.py`.

La pregunta es si el modelo tiene disponible la alternativa correcta en capas
intermedias cuando su respuesta final es incorrecta. Se reporta:

  acc(l)        fraccion de items donde el J-lens en la capa l elige la correcta
  recuperacion  acc(l) restringido a los items que el modelo FALLA. Es el numero
                que importa: si es alto, la informacion estaba y se perdio.
  fuga          items que el J-lens acierta en l y el modelo falla al final
  arrastre      items que el J-lens falla en l y el modelo acierta al final

Referencia obligada: el azar no es 1/5 sino la **tasa base** de la alternativa
mas frecuente en el subconjunto, y ademas hay que compararlo con el logit lens,
que es el control. Sin eso, un readout que siempre diga "c" pareceria informativo.

    python shared/jlens/mcq_analiza.py --in_dir /data/jlens/mcq
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in_dir", default="/data/jlens/mcq")
    ap.add_argument("--out", default="")
    ap.add_argument("--patron", default="mcq_shard*.jsonl",
                    help="patron de los jsonl; el experimento cloze usa cloze_shard*.jsonl")
    args = ap.parse_args()

    filas = []
    for f in sorted(glob.glob(os.path.join(args.in_dir, args.patron))):
        with open(f) as fh:
            filas += [json.loads(l) for l in fh if l.strip()]
    if not filas:
        raise SystemExit(f"sin datos en {args.in_dir}")

    capas = sorted({int(k) for k in filas[0]["jlens"]})
    fallos = [r for r in filas if not r["ok_modelo"]]
    aciertos = [r for r in filas if r["ok_modelo"]]
    print(f"[mcq] {len(filas)} items · modelo acierta {len(aciertos)} "
          f"({len(aciertos)/len(filas):.1%}), falla {len(fallos)}")

    # Tasa base: si siempre respondieramos la letra mas frecuente.
    def tasa_base(sub):
        if not sub:
            return 0.0
        c = collections.Counter(r["correct"] for r in sub)
        return c.most_common(1)[0][1] / len(sub)

    tb_todos, tb_fallos = tasa_base(filas), tasa_base(fallos)
    print(f"[mcq] tasa base (letra mas frecuente): todos {tb_todos:.1%} · fallos {tb_fallos:.1%}")

    print(f"\n[mcq] capa   acc J-lens  acc logit  |  recuperacion J  recuperacion logit")
    resumen = {"n": len(filas), "n_fallos": len(fallos), "tasa_base": tb_todos,
               "tasa_base_fallos": tb_fallos, "por_capa": {}}
    for l in capas:
        k = str(l)
        acc_j = sum(r["jlens"][k]["pred"] == r["correct"] for r in filas) / len(filas)
        acc_l = sum(r["logit"][k]["pred"] == r["correct"] for r in filas) / len(filas)
        rec_j = (sum(r["jlens"][k]["pred"] == r["correct"] for r in fallos) / len(fallos)
                 if fallos else float("nan"))
        rec_l = (sum(r["logit"][k]["pred"] == r["correct"] for r in fallos) / len(fallos)
                 if fallos else float("nan"))
        marca = "  <<<" if rec_j > max(rec_l, tb_fallos) else ""
        print(f"[mcq] L{l:02d}    {acc_j:8.1%}   {acc_l:8.1%}  |  {rec_j:12.1%}   {rec_l:16.1%}{marca}")
        resumen["por_capa"][k] = {"acc_jlens": acc_j, "acc_logit": acc_l,
                                  "recuperacion_jlens": rec_j, "recuperacion_logit": rec_l}

    # Fuga y arrastre en la capa donde la recuperacion es maxima.
    mejor = max(capas, key=lambda l: resumen["por_capa"][str(l)]["recuperacion_jlens"])
    k = str(mejor)
    fuga = sum(r["jlens"][k]["pred"] == r["correct"] for r in fallos)
    arrastre = sum(r["jlens"][k]["pred"] != r["correct"] for r in aciertos)
    print(f"\n[mcq] capa de maxima recuperacion: L{mejor}")
    print(f"[mcq]   fuga     : {fuga}/{len(fallos)} items que L{mejor} acierta y el modelo pierde")
    print(f"[mcq]   arrastre : {arrastre}/{len(aciertos)} items que L{mejor} falla y el modelo salva")
    resumen["capa_max_recuperacion"] = mejor
    resumen["fuga"] = [fuga, len(fallos)]
    resumen["arrastre"] = [arrastre, len(aciertos)]

    # ¿El readout intermedio predice que el modelo va a fallar?
    print(f"\n[mcq] ¿sirve de senal de alerta? acuerdo entre el J-lens en la capa l "
          f"y la salida del modelo:")
    print(f"[mcq] capa   acuerdo   acuerdo|acierta   acuerdo|falla")
    for l in capas:
        k = str(l)
        ac = sum(r["jlens"][k]["pred"] == r["pred_modelo"] for r in filas) / len(filas)
        ac_ok = (sum(r["jlens"][k]["pred"] == r["pred_modelo"] for r in aciertos) / len(aciertos)
                 if aciertos else float("nan"))
        ac_no = (sum(r["jlens"][k]["pred"] == r["pred_modelo"] for r in fallos) / len(fallos)
                 if fallos else float("nan"))
        resumen["por_capa"][k].update(acuerdo=ac, acuerdo_si_acierta=ac_ok, acuerdo_si_falla=ac_no)
        print(f"[mcq] L{l:02d}   {ac:7.1%}   {ac_ok:13.1%}   {ac_no:13.1%}")
    print("[mcq] Si 'acuerdo|falla' es mucho menor que 'acuerdo|acierta', el desacuerdo entre")
    print("[mcq] capas intermedias y salida es una senal utilizable de que la respuesta es mala.")

    # Detector: marcar como sospechosos los items donde el J-lens en la capa l
    # discrepa de la salida. Lo que importa no es el acuerdo sino el *lift*:
    # cuanto sube la probabilidad de error entre los marcados frente a la basal.
    base_err = len(fallos) / len(filas)
    print(f"\n[mcq] detector por desacuerdo · P(error) basal = {base_err:.1%}")
    print("[mcq]        ---------- J-lens ----------   ---------- logit lens ----------")
    print("[mcq] capa   marcados  P(err|marc)  lift  rec   marcados  P(err|marc)  lift  rec")
    for l in capas:
        k = str(l)
        celdas = []
        for cual in ("jlens", "logit"):
            marcados = [r for r in filas if r[cual][k]["pred"] != r["pred_modelo"]]
            if not marcados:
                celdas.append(f"{0:8d}  {'-':>11}  {'-':>4}  {'-':>4}")
                continue
            malos = sum(1 for r in marcados if not r["ok_modelo"])
            prec = malos / len(marcados)
            rec = malos / len(fallos) if fallos else float("nan")
            lift = prec / base_err if base_err else float("nan")
            resumen["por_capa"][k].update(**{
                f"det_{cual}_marcados": len(marcados), f"det_{cual}_precision": prec,
                f"det_{cual}_lift": lift, f"det_{cual}_recall": rec})
            celdas.append(f"{len(marcados):8d}  {prec:10.1%}  {lift:4.2f}x {rec:5.1%}")
        print(f"[mcq] L{l:02d}   " + "   ".join(celdas))
    print("[mcq] El logit lens es el CONTROL: si iguala al J-lens, la señal no es del metodo.")

    ruta = args.out or os.path.join(args.in_dir, "mcq_resumen.json")
    with open(ruta, "w") as fh:
        json.dump(resumen, fh, indent=2, ensure_ascii=False)
    print(f"\n[mcq] -> {ruta}")


if __name__ == "__main__":
    main()
