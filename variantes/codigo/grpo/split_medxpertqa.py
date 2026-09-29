#!/usr/bin/env python3
"""
split_medxpertqa.py — parte MedXpertQA-es en mitad entrenamiento, mitad arnes.
==============================================================================
POR QUE SE HACE, Y QUE CUESTA
El pool es demasiado facil para el checkpoint de partida: medido en el smoke,
el 81.2 % de los grupos llegan a >=95 % de acuerdo intra-grupo, y un grupo con
recompensa uniforme aporta poca o ninguna ventaja tras centrar. MedXpertQA es
lo mas dificil que tenemos.

El coste hay que decirlo entero: MedXpertQA **no tiene split de entrenamiento**
(`Text/dev` son 5 items, `MM` son imagenes), asi que lo que entra al pool sale
del benchmark. Partirlo 50/50 deja la vara mas dura en ~950 items, con el error
estandar que eso implica (~1.6 puntos porcentuales sobre una proporcion del
50 %). Sigue siendo util para comparar NUESTROS modelos entre si; no para
afirmaciones finas.

El split es por SEMILLA DERIVADA DEL INDICE, como todo en el proyecto:
reproducible y distinto por item. Y es ESTABLE: al reejecutar, el mismo item
cae siempre del mismo lado, asi que un item que ya entreno no puede acabar en
el benchmark por relanzar el script.

QUE TOCA, Y QUE NO
  escribe   data/mcq_medxpertqa_es.json                 (mitad ENTRENAMIENTO)
  reescribe prompts/medxpertqa_es_original_formatted.json  (mitad ARNES)
  respalda  el fichero original con fecha, convencion de la casa

La mitad de entrenamiento sale de `prompts/`, asi que deja de estar protegida
por el filtro de contaminacion del pool — que es exactamente lo que se quiere,
y por eso el reparto tiene que ser correcto a la primera. Se verifica que las
dos mitades son disjuntas antes de escribir nada.

Uso:
  python3 grpo/split_medxpertqa.py --dry_run
  python3 grpo/split_medxpertqa.py
  python3 grpo/split_medxpertqa.py --frac_train 0.5 --semilla 1234
"""
import argparse
import collections
import datetime
import json
import os
import shutil
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, AQUI)
from build_grpo_pool import rng_item, hstem     # noqa: E402

ARNES = os.path.join(RAIZ, "prompts", "medxpertqa_es_original_formatted.json")
POOL = os.path.join(RAIZ, "data", "mcq_medxpertqa_es.json")


def main():
    ap = argparse.ArgumentParser(
        description="Parte MedXpertQA-es entre entrenamiento y arnes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Uso:")[-1])
    ap.add_argument("--frac_train", type=float, default=0.5,
                    help="fraccion que va al POOL de entrenamiento "
                         "(default: %(default)s)")
    ap.add_argument("--semilla", type=int, default=1234)
    ap.add_argument("--dry_run", action="store_true",
                    help="calcula el reparto y lo imprime sin escribir nada")
    args = ap.parse_args()

    if not 0 < args.frac_train < 1:
        raise SystemExit(f"✗ --frac_train fuera de (0,1): {args.frac_train}")
    if not os.path.exists(ARNES):
        raise SystemExit(f"✗ no existe {ARNES}\n"
                         f"  genera primero: python3 grpo/translate_bench.py "
                         f"--dataset medxpertqa")

    items = json.load(open(ARNES, encoding="utf-8"))
    if not items:
        raise SystemExit(f"✗ {ARNES} esta vacio")

    # Si ya se partio antes, el fichero del arnes solo tiene su mitad. Se
    # detecta para no volver a partir sobre lo partido, que iria dejando el
    # benchmark en un cuarto, un octavo...
    if os.path.exists(POOL):
        ya = json.load(open(POOL, encoding="utf-8"))
        print(f"⚠ {POOL} ya existe con {len(ya)} items: el reparto YA se hizo.")
        print(f"  El arnes tiene {len(items)}. Volver a partir dejaria el "
              f"benchmark en la mitad de la mitad.")
        print(f"  Si de verdad quieres rehacerlo, borra los dos ficheros y "
              f"regenera con translate_bench.py.")
        return

    # reparto por semilla derivada del INDICE: estable entre corridas
    train, evalu = [], []
    for r in items:
        idx = r.get("parent_numero")
        if idx is None:
            idx = int(hstem(r["stem"])[:8], 16)
        (train if rng_item(idx, args.semilla, sal=17).random() < args.frac_train
         else evalu).append(r)

    # --- verificaciones ANTES de tocar el disco ---------------------------
    h_tr = {hstem(r["stem"]) for r in train}
    h_ev = {hstem(r["stem"]) for r in evalu}
    solape = h_tr & h_ev
    if solape:
        raise SystemExit(f"✗ {len(solape)} enunciados en las DOS mitades. "
                         f"No se escribe nada.")
    if len(train) + len(evalu) != len(items):
        raise SystemExit("✗ el reparto pierde items")
    if not train or not evalu:
        raise SystemExit("✗ una de las mitades quedo vacia")

    print(f">>> MedXpertQA-es: {len(items)} items")
    print(f"    ENTRENAMIENTO {len(train):>5}  ({len(train)/len(items):.1%}) -> {POOL}")
    print(f"    ARNES         {len(evalu):>5}  ({len(evalu)/len(items):.1%}) -> {ARNES}")
    print(f"    disjuntos por enunciado: ✓")
    import math
    ee = math.sqrt(0.25 / len(evalu))
    print(f"    error estandar del benchmark a p=0.5: ±{ee:.4f} "
          f"({ee*100:.1f} puntos)")

    if args.dry_run:
        print("\n  --dry_run: no se escribio nada")
        return

    # --- respaldo fechado, convencion del repo ----------------------------
    sello = datetime.date.today().isoformat()
    bak = f"{ARNES}.bak_split_{sello}"
    if not os.path.exists(bak):
        shutil.copy2(ARNES, bak)
        print(f"    respaldo: {bak}")

    # --- mitad de entrenamiento, en el esquema de los data/mcq_*.json -----
    pool = [{"id": f"medxpertqa_es_tr_{i:05d}",
             "fuente": "medxpertqa_es",
             "stem": r["stem"],
             "options": r["options"],
             "correct": r["correct_letter"],
             "explicacion": "",
             "meta": {"origen": "MedXpertQA Text", "split": "train",
                      "question_id_original": r.get("question_id")}}
            for i, r in enumerate(train)]
    json.dump(pool, open(POOL, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # --- mitad de arnes: se REESCRIBE el fichero con solo su parte --------
    json.dump(evalu, open(ARNES, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    print(f"\n  ✓ escrito {POOL} ({len(pool)})")
    print(f"  ✓ reescrito {ARNES} ({len(evalu)})")
    c = collections.Counter(r["correct_letter"] for r in evalu)
    print(f"    clave del benchmark: {dict(sorted(c.items()))}")
    print("\n  OJO: la mitad de entrenamiento ya NO esta en prompts/, asi que "
          "deja de\n  estar protegida por el filtro de contaminacion del pool. "
          "Es lo buscado,\n  pero significa que este reparto no se puede "
          "deshacer entrenando.")


if __name__ == "__main__":
    main()
