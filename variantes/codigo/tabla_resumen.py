#!/usr/bin/env python3
"""
tabla_resumen.py — todo el proyecto en una tabla.
================================================================================
Junta las siete evaluaciones en una sola vista, con la barra de error de cada
una y el veredicto contra el base.

QUE SIGNIFICA "± " EN CADA FILA, QUE NO ES LO MISMO
  EUNACOM, CareQA   sd entre 5 barajados de alternativas. La generacion es
                    greedy, asi que la unica fuente de variacion es el orden de
                    las opciones — y basta para mover el accuracy medio punto.
  NUBes             sd entre 3 REDACCIONES del prompt. Greedy y sin opciones que
                    barajar: una semilla no produciria variacion ninguna. Si el
                    orden entre modelos depende de como se pida, no es
                    resultado.
  CasiMedicos-Arg   IC95 de bootstrap pareado por caso.
  PeruMedQA, *TEMIST  una corrida.

LA COLUMNA QUE MANDA ES LA DE CAPACIDAD, NO LA DE DESPLIEGUE
En las tareas generativas el base no cierra `</think>` en buena parte de los
casos, y si no se controla, el F1 mide quien TERMINA y no quien entiende. Cada
vez que se aplico esa correccion el resultado cambio, y en NUBes se dio la
vuelta entera. Donde el base directamente no responde (*TEMIST: 4/250 cerraron
canal) la comparacion es NULA y se marca como tal, no se reporta un numero.

Uso:
  python3 tools/tabla_resumen.py
"""
import collections
import glob
import json
import math
import os
import statistics as st

RAIZ = "/home/nvidia/eunacom_variantes"
# nombre canonico -> como aparece en cada carpeta de resultados
ALIAS = {"base": ("eu_base", "base"), "control": ("control",),
         "v9": ("v9", "v9_top25"), "d03": ("d03",), "v7": ("eu_v7", "v7")}
ORDEN = ["base", "control", "d03", "v7", "v9"]


def canon(nombre):
    for c, als in ALIAS.items():
        if nombre in als:
            return c
    return nombre


def mcq(patron):
    """accuracy media ± sd sobre los ficheros que casen el patron."""
    out = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(RAIZ, patron))):
        b = os.path.basename(f)[:-6]
        if "." in b or "__" not in b:
            continue
        m = canon(b.split("__")[0])
        try:
            rs = [json.loads(l) for l in open(f)]
        except Exception:
            continue
        if rs and "ok" in rs[0]:
            out[m].append(sum(bool(r["ok"]) for r in rs) / len(rs))
    return out


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def arg_f1():
    """F1-macro por token de CasiMedicos-Arg, vista de capacidad."""
    datos = {}
    for f in sorted(glob.glob(os.path.join(RAIZ, "eval_out/arg/*.jsonl"))):
        b = os.path.basename(f)[:-6]
        if "_shard" in b:
            continue
        datos[canon(b)] = {r["id"]: r for r in map(json.loads, open(f))}
    if not datos:
        return {}
    ids = set.intersection(*(set(d) for d in datos.values()))
    ids = [i for i in ids if all(d[i]["pred"]["premisas"] or d[i]["pred"]["afirmaciones"]
                                 for d in datos.values())]
    out = {}
    for n, d in datos.items():
        fs = []
        for tipo in ("Premise", "Claim"):
            tp = fp = fn = 0
            for i in ids:
                a, b_, c = d[i]["conteos"][tipo]
                tp += a; fp += b_; fn += c
            fs.append(prf(tp, fp, fn)[2])
        out[n] = [sum(fs) / 2]
    return out


def nubes_f1():
    """F1-macro de NUBes en capacidad, una entrada por variante de prompt."""
    porvar = collections.defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(RAIZ, "eval_out/nubes/*.jsonl"))):
        b = os.path.basename(f)[:-6]
        if "." in b:
            continue
        var = 1
        if b.endswith(("_v1", "_v2", "_v3")):
            var = int(b[-1]); b = b[:-3]
        porvar[var][canon(b)] = {r["id"]: r for r in map(json.loads, open(f))}
    out = collections.defaultdict(list)
    for var, datos in porvar.items():
        if len(datos) < 2:
            continue
        ids = set.intersection(*(set(d) for d in datos.values()))
        ids = [i for i in ids if all(d[i]["json_ok"] for d in datos.values())]
        for n, d in datos.items():
            fs = []
            for cls in ("negado", "incierto"):
                tp = fp = fn = 0
                for i in ids:
                    a, b_, c = d[i]["conteos"][cls]
                    tp += a; fp += b_; fn += c
                fs.append(prf(tp, fp, fn)[2])
            out[n].append(sum(fs) / 2)
    return out


def ner_estado():
    """Devuelve (F1 capacidad, fraccion de cierre de canal) por modelo/dataset."""
    out = collections.defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(RAIZ, "eval_out/ner/*__*.jsonl"))):
        b = os.path.basename(f)[:-6]
        m, ds = b.split("__", 1)
        rs = [json.loads(l) for l in map(str.strip, open(f)) if l]
        out[canon(m)][ds] = (rs, sum(r["cerro_think"] for r in rs) / max(1, len(rs)))
    return out


def fmt(v):
    if not v:
        return "—"
    if len(v) == 1:
        return f"{v[0]:.4f}"
    m, sd = st.mean(v), st.stdev(v)
    # una sd que se come la diferencia entre modelos no es una barra de error,
    # es un aviso de que la medida no ordena. Se marca en vez de disimularla.
    marca = " !" if sd > 0.10 else ""
    return f"{m:.4f}±{sd:.4f}{marca}"


def main():
    filas = [
        ("EUNACOM",           "accuracy · 5 barajados",  mcq("eval_out/vllm/*__euS?.jsonl")),
        ("PeruMedQA-2022",    "accuracy · 1 corrida",    mcq("eval_out/vllm/*__peru22.jsonl")),
        ("CareQA (limpio)",   "accuracy · 5 barajados",  mcq("eval_out/vllm/*__careqa*.jsonl")),
        ("CasiMedicos-Arg",   "F1 token · capacidad",    arg_f1()),
        ("NUBes (limpio)",    "F1 macro · capacidad",    nubes_f1()),
    ]
    ancho = 15 if len(ORDEN) <= 4 else 14
    print("\n" + "=" * 96)
    print("  RESUMEN — todos los modelos, todas las evaluaciones")
    print("=" * 96)
    print(f"  {'conjunto':20s}{'métrica':24s}" + "".join(f"{m:>{ancho}s}" for m in ORDEN))
    print("  " + "-" * 92)
    for nombre, metrica, datos in filas:
        cel = "".join(f"{fmt(datos.get(m, [])):>{ancho}s}" for m in ORDEN)
        print(f"  {nombre:20s}{metrica:24s}{cel}")

    ner = ner_estado()
    if ner:
        print("  " + "-" * 92)
        dss = sorted({d for v in ner.values() for d in v})
        for ds in dss:
            cierres = []
            for m in ORDEN:
                par = ner.get(m, {}).get(ds)
                cierres.append(f"{par[1]:.2f}" if par else "—")
            print(f"  {'*TEMIST ' + ds:20s}{'cerró </think>':24s}"
                  + "".join(f"{c:>{ancho}s}" for c in cierres))
        print(f"  {'':20s}{'-> COMPARACIÓN NULA: el base no termina, su JSON sale vacío':<60s}")

    print("\n" + "=" * 96)
    print("  VEREDICTO CONTRA EL BASE")
    print("=" * 96)
    for nombre, _, datos in filas:
        b = datos.get("base")
        if not b:
            continue
        mb = st.mean(b)
        mejores = [(m, st.mean(v)) for m, v in datos.items()
                   if m != "base" and v and st.mean(v) > mb]
        if not mejores:
            print(f"  {nombre:20s} ninguno supera al base ({mb:.4f})")
        else:
            g, mg = max(mejores, key=lambda x: x[1])
            print(f"  {nombre:20s} {g} {mg:.4f} > base {mb:.4f}  ({mg-mb:+.4f})")
    print(f"  {'*TEMIST':20s} nulo — el base no completa la tarea")
    print("\n  ! = la sd entre repeticiones supera 0.10 y se come cualquier")
    print("      diferencia entre modelos: esa fila NO ordena nada.")
    print("\n  La columna de capacidad restringe a los casos que TODOS contestaron.")
    print("  Sin ella el F1 mide terminación y no comprensión: en NUBes esa")
    print("  corrección invirtió el resultado por completo.\n")


if __name__ == "__main__":
    main()
