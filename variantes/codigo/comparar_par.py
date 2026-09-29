#!/usr/bin/env python3
"""
comparar_par.py — compara DOS corridas de eval sobre los mismos qid.
====================================================================
Generico: dos jsonl del harness, analisis apareado, McNemar exacto. Existe
porque ya van tres comparaciones de dos corridas en este proyecto (4096 vs
8192, con vs sin instruccion de idioma, con vs sin presupuesto) y hacer el
python a mano cada vez invita a contar los imparseables de una forma en una y
de otra en la siguiente.

Convencion del harness, respetada aqui: acc(texto) EXCLUYE los imparseables en
vez de contarlos como error. acc(elicit) es la metrica de decision.

Uso:
  python3 tools/comparar_par.py --a <ref.jsonl> --b <nueva.jsonl> \\
      --etiquetas "max_new 4096" "max_new 8192"
"""
import argparse
import collections
import json
import math


def leer(p):
    return {json.loads(l)["qid"]: json.loads(l) for l in open(p) if l.strip()}


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="corrida de referencia")
    ap.add_argument("--b", required=True, help="corrida nueva")
    ap.add_argument("--etiquetas", nargs=2, default=["A", "B"])
    args = ap.parse_args()

    A, B = leer(args.a), leer(args.b)
    q = sorted(set(A) & set(B))
    ea, eb = args.etiquetas
    print(f">>> {len(q)} qid en comun  (A={len(A)}, B={len(B)})")

    def fila(et, R):
        n = len(q)
        acc = sum(R[k]["ok"] for k in q) / n
        con = [k for k in q if R[k].get("pred_text") is not None]
        at = sum(R[k]["pred_text"] == R[k]["correct"] for k in con) / len(con) if con else float("nan")
        fin = sum(1 for k in q if R[k].get("finished")) / n
        L = sorted(len(str(R[k].get("response", "")).split()) for k in q)
        tt = [R[k]["think_tokens"] for k in q if R[k].get("think_tokens") is not None]
        print(f"  {et:22s} acc(elic)={acc:.4f}  acc(texto)={at:.4f} (n={len(con)})  "
              f"finished={fin:.3f}")
        print(f"  {'':22s} palabras media={sum(L)/n:6.0f} p50={L[n//2]:5d} p90={L[int(.9*n)]:5d}")
        if tt:
            t = sorted(tt)
            print(f"  {'':22s} think_tok media={sum(t)/len(t):6.0f} p50={t[len(t)//2]:5d}")
        sr = collections.Counter(R[k].get("stop_reason") for k in q)
        print(f"  {'':22s} stop={dict(sr)}")
        return acc

    aa = fila(ea, A)
    ab = fila(eb, B)

    b = sum(1 for k in q if A[k]["ok"] and not B[k]["ok"])
    c = sum(1 for k in q if B[k]["ok"] and not A[k]["ok"])
    p = mcnemar(b, c)
    igual = sum(1 for k in q if A[k]["pred_elicit"] == B[k]["pred_elicit"])
    print(f"\n  delta acc(elicit) = {ab-aa:+.4f}")
    print(f"  solo {ea}: {b}   solo {eb}: {c}   McNemar p={p:.4f} "
          f"({'significativo' if p < 0.05 else 'NO significativo'})")
    print(f"  misma letra elicitada: {igual}/{len(q)}  ({igual/len(q):.1%})")
    if p >= 0.05:
        print(f"\n  Con {b+c} pares discordantes, este test solo detecta efectos")
        print( "  grandes. 'no significativo' no es 'no hay efecto'.")


if __name__ == "__main__":
    main()
