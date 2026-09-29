#!/usr/bin/env python3
"""
hacer_noto_train.py — items de entrenamiento con "Ninguna de las anteriores".
=============================================================================
POR QUE HACEN FALTA
Medido sobre las 1229 con los tres modelos, la penalizacion por NOTA
(noto_distractor − noto, que es el par apareado limpio porque comparten la
distribucion marginal de posicion de NOTA):

    base          0.8845 -> 0.6013   = -28.3 puntos
    v5 top25      0.8657 -> 0.5500   = -31.6
    v5 full       0.8365 -> 0.4394   = -39.7

El SFT no solo no arregla la resistencia a "ninguna de las anteriores": la
EMPEORA, y el orden sigue a cuanto se movieron los pesos. El mecanismo es
transparente: los ~14 000 MCQ del corpus enseñan a discriminar entre
alternativas sustantivas y casi ninguno tiene NOTA como respuesta correcta. Se
refuerza "elige siempre una opcion real".

LAS DOS MITADES SON OBLIGATORIAS
  positivo  NOTA sustituye a la alternativa CORRECTA  -> NOTA es la respuesta
  negativo  NOTA sustituye a una INCORRECTA           -> la respuesta no cambia

Solo con los positivos se enseñaria "si ves NOTA, eligela", y eso hundiria la
condicion `noto_distractor`, que hoy esta sana (0.84-0.88). Es la misma logica
de control con la que se construyo la suite de evaluacion
(`tools/make_noto_distractor.py`).

NOTA VA EN EL SLOT DE LA QUE SUSTITUYE, no en uno nuevo: asi la distribucion de
posiciones de NOTA hereda la de las claves, que ya esta rebarajada y plana, y no
se introduce un sesgo posicional nuevo.

Los enunciados salen del pool de MCQ ya limpio y deduplicado. El mismo stem
puede aparecer en su version original y en su version NOTA: es deseable, enseña
que la respuesta depende de las alternativas y no del enunciado.

Uso:
  python3 tools/hacer_noto_train.py --fuente data/mcq_limpio.json \\
      --n 1200 --salida data/mcq_noto_train.json
"""
import argparse
import collections
import json
import random

NOTA = "Ninguna de las anteriores"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuente", default="data/mcq_limpio.json")
    ap.add_argument("--n", type=int, default=1200, help="total, mitad y mitad")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--semilla", type=int, default=42)
    args = ap.parse_args()

    pool = [q for q in json.load(open(args.fuente))
            if len(q.get("options") or {}) >= 4
            and not any(NOTA.lower() in str(t).lower()
                        for t in q["options"].values())]
    rng = random.Random(args.semilla)
    rng.shuffle(pool)
    n_pos = args.n // 2
    sel = pool[:args.n]
    print(f">>> pool utilizable: {len(pool)} · se toman {len(sel)}")

    out = []
    pos_letra = collections.Counter()
    for i, q in enumerate(sel):
        ops = dict(q["options"])
        corr = q["correct"]
        if i < n_pos:
            # POSITIVO: NOTA ocupa el slot de la correcta -> NOTA es la respuesta
            ops[corr] = NOTA
            nueva = corr
            tipo = "noto_positivo"
        else:
            # NEGATIVO: NOTA ocupa el slot de una INCORRECTA -> no cambia nada
            incorrectas = [l for l in ops if l != corr]
            if not incorrectas:
                continue
            slot = rng.choice(incorrectas)
            ops[slot] = NOTA
            nueva = corr
            tipo = "noto_negativo"
        pos_letra[(tipo, nueva if tipo == "noto_positivo" else "-")] += 1
        out.append({
            "id": f"{tipo}_{q['id']}",
            "fuente": f"{q.get('fuente','?')}_{tipo}",
            "stem": q["stem"],
            "options": ops,
            "correct": nueva,
            "explicacion": "",
            "meta": {"tipo": tipo, "id_origen": q["id"],
                     "correcta_original": corr},
        })

    t = collections.Counter(r["meta"]["tipo"] for r in out)
    print(f"    positivos (NOTA es la respuesta): {t['noto_positivo']}")
    print(f"    negativos (NOTA es distractor)  : {t['noto_negativo']}")
    p = collections.Counter(r["correct"] for r in out if r["meta"]["tipo"] == "noto_positivo")
    tot = sum(p.values()) or 1
    print("    posicion de NOTA en los positivos: " +
          "  ".join(f"{k}={p[k]} ({p[k]/tot:.0%})" for k in sorted(p)))

    with open(args.salida, "w") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"\n✓ {len(out)} items -> {args.salida}")
    print("  SIGUIENTE: generarles CoT con el base (rejection sampling).")
    print("  Ojo: el base es MALO en NOTA (0.60), asi que la tasa de aceptacion")
    print("  de los positivos sera baja. Eso es informacion, no un fallo.")


if __name__ == "__main__":
    main()
