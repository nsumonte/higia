#!/usr/bin/env python3
"""
arg_resumen.py — junta las corridas de eval_argmining y separa los dos efectos.
================================================================================
EL PROBLEMA QUE RESUELVE
En CasiMedicos-Arg el base no cierra `</think>` en la mayoria de los casos: se
queda en bucle dentro del canal y nunca emite el JSON. Los modelos SFT si
terminan (0.945 y 0.969 de respuestas terminadas en EUNACOM contra 0.780 del
base). Si se reporta un unico F1, ese F1 mide sobre todo QUIEN TERMINA, no quien
descompone mejor el argumento, y los SFT ganan por una razon que ya sabiamos.

Por eso se reportan dos vistas de la MISMA corrida:

  DESPLIEGUE  — todos los casos. No contestar cuenta como recall 0. Es lo que
                se obtiene en la practica si le pides esto al modelo.
  CAPACIDAD   — solo los casos en que TODOS los modelos produjeron JSON. Compara
                calidad estructural con la terminacion neutralizada. Es la vista
                que responde "¿mejoro el SFT la estructura del razonamiento?".

La vista de capacidad esta sesgada a favor del base: son los casos que EL supo
terminar, o sea los faciles para el. Si aun asi pierde, el resultado es solido.

AVISO DE CONTAMINACION, IMPRESCINDIBLE AL REPORTAR
Los 622 casos de CasiMedicos entraron enteros en el corpus de v5/v7/v9
(verificado 622/622). Los SFT han visto estos textos; las etiquetas
argumentativas no las ha visto nadie.

Uso:
  python3 tools/arg_resumen.py --entrada nombre=ruta.jsonl [nombre=ruta.jsonl ...]
"""
import argparse
import json
import random


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def boot(nombres, datos, ids, n_rep=2000, semilla=0):
    """IC del 95% del F1-macro y test pareado contra el mejor modelo.

    El remuestreo es POR CASO y el MISMO para todos los modelos (bootstrap
    pareado): cada replica reordena la lista de casos una sola vez y recalcula
    el F1 de los cuatro sobre esa misma lista. Asi la varianza que se mide es la
    de la diferencia entre modelos, no la de que casos tocaron, que es la que
    domina si se remuestrea cada modelo por su cuenta.

    El F1 se recalcula agregando TP/FP/FN de la replica, no promediando F1 por
    caso: el F1 no es lineal y el promedio de F1 por caso no es el F1 global.
    """
    rng = random.Random(semilla)
    n = len(ids)
    reps = {nom: [] for nom in nombres}
    for _ in range(n_rep):
        muestra = [ids[rng.randrange(n)] for _ in range(n)]
        for nom in nombres:
            f1s = []
            for tipo in ("Premise", "Claim"):
                tp = fp = fn = 0
                for i in muestra:
                    c = datos[nom][i]["conteos"][tipo]
                    tp += c[0]; fp += c[1]; fn += c[2]
                f1s.append(prf(tp, fp, fn)[2])
            reps[nom].append(sum(f1s) / 2)
    return reps


def tabla(titulo, nombres, datos, ids, nota, con_ic=True):
    print(f"\n{'='*78}\n{titulo}\n  {nota}\n  {len(ids)} casos\n{'='*78}")
    print(f"  {'modelo':16s}{'P-Prem':>8s}{'R-Prem':>8s}{'F1-Prem':>9s}"
          f"{'P-Claim':>9s}{'R-Claim':>9s}{'F1-Claim':>10s}{'F1-macro':>10s}")
    for n in nombres:
        f1s, cols = [], []
        for tipo in ("Premise", "Claim"):
            tp = fp = fn = 0
            for i in ids:
                c = datos[n][i]["conteos"][tipo]
                tp += c[0]; fp += c[1]; fn += c[2]
            p, r, f = prf(tp, fp, fn)
            cols += [p, r, f]; f1s.append(f)
        print(f"  {n:16s}{cols[0]:8.3f}{cols[1]:8.3f}{cols[2]:9.3f}"
              f"{cols[3]:9.3f}{cols[4]:9.3f}{cols[5]:10.3f}"
              f"{sum(f1s)/2:10.3f}")
    if not con_ic:
        return
    reps = boot(nombres, datos, ids)
    mejor = max(nombres, key=lambda x: sum(reps[x]) / len(reps[x]))
    print(f"\n  bootstrap pareado por caso, 2000 replicas · referencia: {mejor}")
    print(f"  {'modelo':16s}{'F1-macro IC95':>22s}{'dif vs '+mejor:>16s}{'p':>9s}")
    for n in nombres:
        v = sorted(reps[n])
        lo, hi = v[int(.025 * len(v))], v[int(.975 * len(v))]
        d = [a - b for a, b in zip(reps[n], reps[mejor])]
        # p de dos colas: proporcion de replicas en que la diferencia cambia de
        # signo respecto a su media (bootstrap percentil)
        pm = sum(d) / len(d)
        p = 2 * min(sum(1 for x in d if x > 0), sum(1 for x in d if x < 0)) / len(d)
        marca = "" if n == mejor else ("  *" if p < 0.05 else "   ")
        print(f"  {n:16s}{'['+format(lo,'.3f')+', '+format(hi,'.3f')+']':>22s}"
              f"{pm:>16.3f}{('—' if n==mejor else format(min(p,1.0),'.3f')):>9s}{marca}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", nargs="+", required=True,
                    help="nombre=ruta.jsonl, una por modelo")
    args = ap.parse_args()

    datos, nombres = {}, []
    for e in args.entrada:
        n, ruta = e.split("=", 1)
        nombres.append(n)
        datos[n] = {r["id"]: r for r in map(json.loads, open(ruta))}

    comunes = set.intersection(*(set(d) for d in datos.values()))
    print(f"\n{len(comunes)} casos evaluados en los {len(nombres)} modelos")

    print(f"\n  {'modelo':16s}{'cerro think':>13s}{'JSON ok':>10s}"
          f"{'tok generados (media)':>24s}")
    for n in nombres:
        rs = [datos[n][i] for i in comunes]
        ct = sum(r["cerro_think"] for r in rs)
        jo = sum(r["json_ok"] for r in rs)
        tg = sum(r.get("n_tok_gen", 0) for r in rs) / max(1, len(rs))
        print(f"  {n:16s}{ct:>7d}/{len(rs):<5d}{jo:>5d}/{len(rs):<4d}{tg:>24.0f}")

    tabla("VISTA DE DESPLIEGUE", nombres, datos, sorted(comunes),
          "todos los casos; no contestar cuenta como recall 0")

    # los 117 de test aparte, por si hiciera falta comparar con el split
    # oficial de HiTZ; el resto de la evidencia usa los 553
    n0 = nombres[0]
    solo_test = sorted(i for i in comunes if datos[n0][i].get("split") == "test")
    if solo_test and len(solo_test) < len(comunes):
        tabla("SOLO EL SPLIT test DE HiTZ", nombres, datos, solo_test,
              "subconjunto, para comparabilidad; menos potencia estadistica")

    inter = sorted(i for i in comunes if all(datos[n][i]["json_ok"] for n in nombres))
    if inter:
        tabla("VISTA DE CAPACIDAD", nombres, datos, inter,
              "solo casos que TODOS contestaron; sesgada a favor del base")
    else:
        print("\n  (sin interseccion: ningun caso lo contestaron todos)")


if __name__ == "__main__":
    main()
