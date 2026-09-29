#!/usr/bin/env python3
"""
eval_grpo.py — analisis del arnes held-out para los checkpoints de GRPO.
=========================================================================
Lo que se puede calcular SIN GPU se calcula sin GPU. El arnes de elicitacion ya
guarda en cada registro la distribucion completa sobre las letras (`scores`),
asi que NLL, ECE, Brier, AUROC de G-NLL, AUROC de entropia semantica y la curva
riesgo-cobertura salen de los JSONL que las corridas dejaron en disco. La GPU
solo hace falta para GENERAR esos JSONL, y de eso se encarga `eval_grpo.sh`
reutilizando `tools/eval_vllm.py`.

CINCO ANALISIS
--------------
1. `--calibracion`  NLL / ECE / Brier / accuracy.  Delega en
                    `tools/calibracion.py`, no lo reimplementa.
2. `--auroc`        AUROC de G-NLL: cuanto separa −log p(letra elegida) los
                    aciertos de los fallos. Es la señal de incertidumbre BARATA
                    del proyecto (base 0.684; los SFT la destruyen, 0.514-0.575)
                    y uno de los criterios de exito (>= 0.65).
3. `--se`           AUROC de entropia semantica sobre N pasadas con las
                    alternativas barajadas de forma INDEPENDIENTE, semilla por
                    indice. La entropia se calcula sobre la opcion CANONICA
                    tras deshacer el barajado: si se calculara sobre la letra,
                    se estaria midiendo el barajado, no la incertidumbre.
                    Criterio de exito: >= 0.72.
4. `--riesgo`       Curva riesgo-cobertura de la abstencion: accuracy sobre lo
                    respondido frente al % respondido. Una abstencion util
                    tiene que subir el accuracy de lo que SI responde; si la
                    curva es plana, el modelo abstiene al azar.
5. `--consistencia` Matriz multiformato sobre los hechos HELD-OUT del pool
                    (`pool_v1.heldout.jsonl`, split nunca entrenado):
                    accuracy por formato y acuerdo entre formatos del mismo
                    `fact_id`.

Uso:
  python3 grpo/eval_grpo.py --auroc eval_out/grpo/*__original.jsonl
  python3 grpo/eval_grpo.py --se eval_out/grpo/ckpt400__euS*.jsonl
  python3 grpo/eval_grpo.py --riesgo eval_out/grpo/ckpt400__original.jsonl
  python3 grpo/eval_grpo.py --consistencia eval_out/grpo/ckpt400__heldout.jsonl
"""
import argparse
import collections
import glob
import json
import math
import os
import sys
import unicodedata
import re

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(AQUI), "tools"))


def norm(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9ñ ]+", " ", t)).strip()


def cargar(patrones):
    rs = []
    for p in patrones:
        for f in sorted(glob.glob(p)) or ([p] if os.path.exists(p) else []):
            for ln in open(f, encoding="utf-8"):
                if ln.strip():
                    r = json.loads(ln)
                    r["_f"] = os.path.basename(f)
                    rs.append(r)
    if not rs:
        raise SystemExit(f"✗ ningun registro en {patrones}")
    return rs


# ------------------------------------------------------------------ AUROC
def auroc(scores, labels):
    """AUROC por el estadistico de Mann-Whitney, con empates a media rango.

    `scores` = puntuacion de INCERTIDUMBRE (mas alto = mas incierto).
    `labels` = 1 si el item es un FALLO. Asi el AUROC mide "cuanto separa la
    incertidumbre los fallos de los aciertos", que es la lectura del proyecto.
    """
    pares = sorted(zip(scores, labels))
    n = len(pares)
    if n == 0:
        return float("nan")
    pos = sum(labels)
    neg = n - pos
    if pos == 0 or neg == 0:
        return float("nan")
    rangos, i = [0.0] * n, 0
    while i < n:
        j = i
        while j + 1 < n and pares[j + 1][0] == pares[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            rangos[k] = r
        i = j + 1
    suma_pos = sum(r for r, (_, l) in zip(rangos, pares) if l == 1)
    return (suma_pos - pos * (pos + 1) / 2.0) / (pos * neg)


def gnll_de(r):
    """−log p(letra elegida). La `scores` del arnes es la masa por letra."""
    sc = r.get("scores") or {}
    if not sc:
        c = r.get("confidence")
        return -math.log(max(float(c), 1e-9)) if c is not None else None
    tot = sum(sc.values())
    if tot <= 0:
        return None
    pred = r.get("pred_elicit") or r.get("pred")
    if pred not in sc:
        return None
    return -math.log(max(sc[pred] / tot, 1e-9))


def analisis_auroc(rs):
    por = collections.defaultdict(list)
    for r in rs:
        por[r["_f"]].append(r)
    print(f"\n{'fichero':46s} {'n':>6s} {'acc':>7s} {'AUROC G-NLL':>12s}")
    print("-" * 76)
    for f, g in sorted(por.items()):
        s, l = [], []
        for r in g:
            u = gnll_de(r)
            if u is None or r.get("ok") is None:
                continue
            s.append(u)
            l.append(0 if r["ok"] else 1)
        if not s:
            print(f"{f:46s} {'-':>6s} {'-':>7s} {'sin scores':>12s}")
            continue
        a = auroc(s, l)
        acc = 1 - sum(l) / len(l)
        marca = ""
        if a == a:
            marca = "  ✓" if a >= 0.65 else "  ✗ (<0.65)"
        print(f"{f:46s} {len(s):6d} {acc:7.4f} {a:12.4f}{marca}")
    print("\n  referencia: base 0.684 · SFT 0.514-0.575 · criterio de exito >= 0.65")


# ------------------------------------------------------------------ SE
def analisis_se(rs):
    """Entropia semantica sobre N pasadas barajadas independientemente.

    Requiere que cada registro traiga `answer_text` o que el fichero de
    preguntas permita mapear letra->texto. Se agrupa por `parent_numero` (o por
    el qid sin el sufijo de condicion) y la entropia se calcula sobre la
    distribucion de RESPUESTAS CANONICAS, no de letras.
    """
    por_item = collections.defaultdict(list)
    for r in rs:
        qid = str(r.get("qid", ""))
        clave = r.get("parent_numero") or qid.split("__")[0]
        por_item[clave].append(r)

    n_pas = collections.Counter(len(v) for v in por_item.values())
    print(f"\n  {len(por_item)} items · pasadas por item: {dict(sorted(n_pas.items()))}")
    if max(n_pas, default=0) < 2:
        raise SystemExit("✗ hace falta mas de una pasada barajada. Genera los "
                         "ficheros euS1..euS10 y pasalos todos juntos.")

    s, l = [], []
    sin_texto = 0
    for clave, g in por_item.items():
        if len(g) < 2:
            continue
        textos = []
        for r in g:
            # deshacer el barajado: la respuesta canonica es el TEXTO de la
            # opcion elegida, no su letra. Sin esto se mide el barajado.
            t = None
            if r.get("pred_texto_opcion"):
                t = r["pred_texto_opcion"]
            elif r.get("options") and (r.get("pred_elicit") or r.get("pred")):
                t = (r["options"] or {}).get(r.get("pred_elicit") or r.get("pred"))
            if t is None:
                sin_texto += 1
                continue
            textos.append(norm(t))
        if len(textos) < 2:
            continue
        c = collections.Counter(textos)
        n = sum(c.values())
        ent = -sum((v / n) * math.log(v / n) for v in c.values())
        correcto = sum(1 for r in g if r.get("ok")) > len(g) / 2
        s.append(ent)
        l.append(0 if correcto else 1)

    if sin_texto:
        print(f"  ⚠ {sin_texto} registros sin texto de opcion: el jsonl del arnes "
              f"tiene que traer `options`.\n    Sin el, la SE se calcularia sobre "
              f"letras y estaria midiendo el barajado.")
    if not s:
        raise SystemExit("✗ no se pudo calcular la entropia sobre ningun item")
    a = auroc(s, l)
    print(f"\n  items usados        {len(s)}")
    print(f"  entropia media      {sum(s)/len(s):.4f}")
    print(f"  accuracy (mayoria)  {1 - sum(l)/len(l):.4f}")
    print(f"  AUROC-SE            {a:.4f}" +
          ("  ✓" if a >= 0.72 else "  ✗ (criterio de exito >= 0.72)"))


# ------------------------------------------------------------------ riesgo
def analisis_riesgo(rs):
    """Curva riesgo-cobertura. Ordena por confianza y barre el umbral.

    Si el modelo emitio `NS`, esos items entran como abstencion explicita a
    cobertura 0. El resto se ordena por confianza descendente.
    """
    abst = [r for r in rs if str(r.get("pred", "")).upper() == "NS"
            or r.get("abstuvo")]
    resp = [r for r in rs if r not in abst and r.get("ok") is not None]
    if not resp:
        raise SystemExit("✗ no hay items respondidos")
    resp.sort(key=lambda r: -(r.get("confidence") or 0.0))
    n_tot = len(rs)
    print(f"\n  total {n_tot} · abstenciones explicitas {len(abst)} "
          f"({len(abst)/n_tot:.1%}) · respondidos {len(resp)}")
    print(f"\n  {'cobertura':>10s} {'accuracy':>9s} {'riesgo':>8s}  umbral conf.")
    print("  " + "-" * 46)
    acum = 0
    for frac in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        k = max(1, int(len(resp) * frac))
        sub = resp[:k]
        acc = sum(1 for r in sub if r["ok"]) / k
        cob = k / n_tot
        print(f"  {cob:10.3f} {acc:9.4f} {1-acc:8.4f}  "
              f"{sub[-1].get('confidence', float('nan')):.4f}")
    base_acc = sum(1 for r in resp if r["ok"]) / len(resp)
    top = resp[:max(1, len(resp) // 2)]
    acc_top = sum(1 for r in top if r["ok"]) / len(top)
    print(f"\n  accuracy al 100% de cobertura  {base_acc:.4f}")
    print(f"  accuracy al 50%  de cobertura  {acc_top:.4f}  "
          f"(+{acc_top-base_acc:.4f})")
    if acc_top - base_acc < 0.02:
        print("  ⚠ la curva es casi plana: la confianza no ordena los aciertos, "
              "o sea que\n    la abstencion no esta seleccionando por lo que dice "
              "seleccionar.")


# ------------------------------------------------------------------ consistencia
def analisis_consistencia(rs):
    """Matriz multiformato sobre hechos held-out."""
    por_fact = collections.defaultdict(dict)
    for r in rs:
        fid = r.get("fact_id")
        tt = r.get("task_type")
        if fid and tt and r.get("ok") is not None:
            por_fact[fid][tt] = bool(r["ok"])
    if not por_fact:
        raise SystemExit("✗ ningun registro con fact_id + task_type + ok. "
                         "¿Es la salida del held-out?")

    formatos = sorted({t for d in por_fact.values() for t in d})
    print(f"\n  {len(por_fact)} hechos held-out · formatos {formatos}")
    print(f"\n  accuracy por formato")
    for t in formatos:
        v = [d[t] for d in por_fact.values() if t in d]
        print(f"    {t:10s} {sum(v):5d}/{len(v):<5d} = {sum(v)/max(1,len(v)):.4f}")

    print(f"\n  acuerdo entre formatos (mismo hecho, ¿mismo resultado?)")
    print(f"    {'par':24s} {'n':>5s} {'acuerdo':>9s} {'ambos ok':>9s}")
    for i, a in enumerate(formatos):
        for b in formatos[i + 1:]:
            g = [d for d in por_fact.values() if a in d and b in d]
            if not g:
                continue
            ac = sum(1 for d in g if d[a] == d[b]) / len(g)
            amb = sum(1 for d in g if d[a] and d[b]) / len(g)
            print(f"    {a+' vs '+b:24s} {len(g):5d} {ac:9.4f} {amb:9.4f}")

    completos = [d for d in por_fact.values() if len(d) == len(formatos)]
    if completos:
        n_ok = collections.Counter(sum(d.values()) for d in completos)
        print(f"\n  hechos con los {len(formatos)} formatos: {len(completos)}")
        print(f"    aciertos por hecho: {dict(sorted(n_ok.items()))}")
        todos = n_ok.get(len(formatos), 0)
        ninguno = n_ok.get(0, 0)
        print(f"    acierta en TODOS  {todos:5d} ({todos/len(completos):.1%})")
        print(f"    falla   en TODOS  {ninguno:5d} ({ninguno/len(completos):.1%})")
        print(f"    inconsistente     {len(completos)-todos-ninguno:5d} "
              f"({(len(completos)-todos-ninguno)/len(completos):.1%})")
        print("\n    Un hecho que se acierta en MCQ y se falla en respuesta corta\n"
              "    es comprension del formato, no del dominio. Esa celda es la\n"
              "    medicion, no un residuo.")


def main():
    ap = argparse.ArgumentParser(
        description="Analisis del arnes held-out para GRPO (T5).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Uso:")[-1])
    ap.add_argument("ficheros", nargs="+", help="JSONL del arnes (admite globs)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--auroc", action="store_true", help="AUROC de G-NLL")
    g.add_argument("--se", action="store_true",
                   help="AUROC de entropia semantica (varias pasadas barajadas)")
    g.add_argument("--riesgo", action="store_true", help="curva riesgo-cobertura")
    g.add_argument("--consistencia", action="store_true",
                   help="matriz multiformato sobre held-out")
    args = ap.parse_args()

    rs = cargar(args.ficheros)
    print("=" * 76)
    print(f"eval_grpo.py · {len(rs)} registros de "
          f"{len({r['_f'] for r in rs})} ficheros")
    print("=" * 76)
    if args.auroc:
        analisis_auroc(rs)
    elif args.se:
        analisis_se(rs)
    elif args.riesgo:
        analisis_riesgo(rs)
    else:
        analisis_consistencia(rs)
    print()


if __name__ == "__main__":
    main()
