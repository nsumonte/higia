#!/usr/bin/env python3
"""
contaminacion.py — busca solape entre las fuentes MCQ y el set de evaluación.
=============================================================================
Paso OBLIGATORIO antes de meter cualquier fuente externa al corpus. HEAD-QA y
CasiMedicos son exámenes MIR españoles y EUNACOM es chileno, así que el solape
literal es poco probable — pero "poco probable" no es una medición, y un solo
ítem filtrado invalida la comparación contra los baselines de 1229 que ya están
corridos.

Método: índice invertido sobre los tokens raros del enunciado, para no hacer
las 16 millones de comparaciones a lo bruto, y luego Jaccard de shingles de
palabras sobre los candidatos. Se reporta también el solape del CONJUNTO DE
OPCIONES, que es la señal más específica: dos preguntas distintas pueden
compartir vocabulario clínico, pero compartir 4 de 5 alternativas literales no
pasa por casualidad.

Umbrales (deliberadamente bajos, para inspeccionar a mano y no para filtrar en
silencio): jaccard_stem >= 0.5 o solape_opciones >= 0.6.

Uso:
  python3 tools/contaminacion.py --mcq data/mcq_fuentes.json
  python3 tools/contaminacion.py --mcq data/mcq_fuentes.json --escribir_limpio data/mcq_limpio.json
"""
import argparse
import collections
import json
import re
import unicodedata

STOP = set("""de la el los las un una unos unas y o u en a al del que se es son con por
para su sus lo le les como mas más pero si no ni cual cuales cuando donde este esta estos
estas ese esa eso aquel aquella ante bajo cabe desde entre hacia hasta segun sin sobre tras
paciente años año edad presenta consulta cuadro siguiente siguientes cual""".split())


def norm(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9ñ ]+", " ", t)


def toks(t):
    return [w for w in norm(t).split() if len(w) > 3 and w not in STOP]


def shingles(t, n=3):
    w = toks(t)
    return set(tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1))) or set(w)


def jac(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcq", required=True)
    ap.add_argument("--eval", default="prompts/mcq_original.json")
    ap.add_argument("--umbral_stem", type=float, default=0.5)
    ap.add_argument("--umbral_opciones", type=float, default=0.6)
    ap.add_argument("--escribir_limpio", default=None,
                    help="si se pasa, escribe las fuentes SIN los items marcados")
    args = ap.parse_args()

    mcq = json.load(open(args.mcq))
    ev = json.load(open(args.eval))
    print(f">>> {len(mcq)} items de fuente contra {len(ev)} de evaluacion")

    # indice invertido sobre tokens del eval, ignorando los muy frecuentes
    idx = collections.defaultdict(set)
    ev_sh, ev_op = {}, {}
    for i, q in enumerate(ev):
        ts = set(toks(q["stem"]))
        for t in ts:
            idx[t].add(i)
        ev_sh[i] = shingles(q["stem"])
        ev_op[i] = set(norm(v) for v in (q.get("options") or {}).values())
    frec = {t for t, s in idx.items() if len(s) > len(ev) * 0.05}
    print(f"    {len(idx)} tokens indexados, {len(frec)} descartados por frecuentes")

    sospechosos = []
    for m in mcq:
        ts = set(toks(m["stem"])) - frec
        cand = collections.Counter()
        for t in ts:
            for i in idx.get(t, ()):
                cand[i] += 1
        if not cand:
            continue
        msh = shingles(m["stem"])
        mop = set(norm(v) for v in m["options"].values())
        for i, _ in cand.most_common(20):
            js = jac(msh, ev_sh[i])
            jo = jac(mop, ev_op[i]) if mop and ev_op[i] else 0.0
            if js >= args.umbral_stem or jo >= args.umbral_opciones:
                sospechosos.append((js, jo, m, ev[i]))

    sospechosos.sort(key=lambda x: -max(x[0], x[1]))
    print(f"\n>>> {len(sospechosos)} pares por encima de umbral "
          f"(stem>={args.umbral_stem} u opciones>={args.umbral_opciones})")
    for js, jo, m, q in sospechosos[:15]:
        print(f"\n  jaccard_stem={js:.3f}  solape_opciones={jo:.3f}")
        print(f"    fuente {m['id']:28s} {m['stem'][:110]}")
        print(f"    eval   {q['question_id']:28s} {q['stem'][:110]}")

    marcados = {m["id"] for _, _, m, _ in sospechosos}
    if not sospechosos:
        print("\n  ✓ ningun par supera el umbral. Las fuentes se pueden usar.")
    else:
        print(f"\n  ⚠ {len(marcados)} items de fuente distintos marcados. "
              "REVISALOS A MANO antes de decidir.")

    if args.escribir_limpio:
        limpio = [m for m in mcq if m["id"] not in marcados]
        with open(args.escribir_limpio, "w") as fh:
            json.dump(limpio, fh, ensure_ascii=False, indent=1)
        print(f"  ✓ {len(limpio)} items (de {len(mcq)}) -> {args.escribir_limpio}")


if __name__ == "__main__":
    main()
