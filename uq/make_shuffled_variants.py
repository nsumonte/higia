#!/usr/bin/env python3
"""
make_shuffled_variants.py — una permutación de opciones por semilla.
=====================================================================
Para cada pregunta y cada semilla s, baraja las opciones y reconstruye el prompt
preservando el formato original (Llama inline / Qwen con saltos de línea). Cada
registro queda AUTOCONTENIDO con el mapeo a la identidad canónica:

  - question_id : el mismo qid original (los pkl no colisionan: cada semilla en su dir)
  - group_id    : qid original (para agrupar Semantic Entropy)
  - prompt      : reconstruido con las opciones barajadas
  - options     : {letra_superficie -> texto}  (barajado)
  - correct_letter      : letra de superficie correcta en ESTA baraja
  - orig_correct_letter : letra correcta canónica (orden original)
  - perm        : {letra_superficie -> letra_canónica}   (para mapear la elección)
  - seed        : índice de la semilla

Salida: <out_dir>/<family>/questions_seed00.json ... questions_seed{K-1}.json

Uso:
  python make_shuffled_variants.py --questions_file data/questions_mcq_llama_formatted.json \
      --family llama --n_seeds 10 --out_dir data/variants
  python make_shuffled_variants.py --questions_file data/questions_mcq_qwen_formatted.json \
      --family qwen  --n_seeds 10 --out_dir data/variants
"""
import argparse
import json
import os
import random
import re


def rebuild_prompt(prompt: str, labels, new_text, end_anchor="Respuesta:"):
    """Reconstruye el bloque de opciones preservando el formato (separador y
    espaciado) del prompt original. Devuelve (nuevo_prompt, ok).

    `end_anchor` es el texto que cierra el bloque de alternativas. Los formatos
    de junio lo traen como "Respuesta:" (default, comportamiento original). Los
    formatos v4 / top25 / MoE NO llevan "Respuesta:" en el prompt (la letra se
    obtiene por elicitación), así que ahí el bloque cierra en "<|im_end|>".
    """
    pre, s1, rest = prompt.partition("Alternativas:")
    mid, s2, post = rest.partition(end_anchor)
    if not s1 or not s2:
        return None, False
    m = re.match(r"^(\s*)(.*?)(\s*)$", mid, re.S)
    leading, core, trailing = m.group(1), m.group(2), m.group(3)
    join = "\n" if "\n" in core else " "
    new_core = join.join(f"{l}) {new_text[l]}" for l in labels)
    new_prompt = pre + "Alternativas:" + leading + new_core + trailing + end_anchor + post
    # verificación: todos los textos nuevos presentes
    ok = all(new_text[l] in new_prompt for l in labels)
    return new_prompt, ok


def make_variant(item, seed, end_anchor="Respuesta:"):
    """Un registro barajado determinista para (qid, seed)."""
    options = item["options"]
    labels = sorted(options.keys())               # ['a','b','c','d','e']
    orig_texts = {l: options[l] for l in labels}
    orig_correct = str(item["correct_letter"]).strip().lower()

    rng = random.Random(f'{item["question_id"]}:{seed}')
    perm_idx = list(range(len(labels)))
    rng.shuffle(perm_idx)                          # posición i de superficie <- canónica perm_idx[i]

    # texto que se muestra en cada letra de superficie
    new_text = {labels[i]: orig_texts[labels[perm_idx[i]]] for i in range(len(labels))}
    # mapeo superficie -> canónica
    perm = {labels[i]: labels[perm_idx[i]] for i in range(len(labels))}
    # letra de superficie cuya canónica es la correcta
    new_correct = next(l for l in labels if perm[l] == orig_correct)

    new_prompt, ok = rebuild_prompt(item["prompt"], labels, new_text, end_anchor)
    if not ok:
        return None
    out = dict(item)  # conserva stem/answer_text/format
    out.update({
        "question_id": item["question_id"],
        "group_id": item["question_id"],
        "prompt": new_prompt,
        "options": new_text,
        "correct_letter": new_correct,
        "orig_correct_letter": orig_correct,
        "perm": perm,
        "seed": seed,
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions_file", required=True)
    ap.add_argument("--family", required=True, choices=["llama", "qwen"])
    ap.add_argument("--n_seeds", type=int, default=10)
    ap.add_argument("--out_dir", default="data/variants")
    ap.add_argument("--end_anchor", default="Respuesta:",
                    help="Texto que cierra el bloque de alternativas. Formatos de junio: 'Respuesta:' (default). Formatos v4/top25/MoE: '<|im_end|>'.")
    args = ap.parse_args()

    with open(args.questions_file, encoding="utf-8") as f:
        questions = json.load(f)

    out_dir = os.path.join(args.out_dir, args.family)
    os.makedirs(out_dir, exist_ok=True)

    for s in range(args.n_seeds):
        variants, failed = [], 0
        for item in questions:
            v = make_variant(item, s, args.end_anchor)
            if v is None:
                failed += 1
                continue
            variants.append(v)
        path = os.path.join(out_dir, f"questions_seed{s:02d}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(variants, f, ensure_ascii=False)
        msg = f"  seed{s:02d}: {len(variants)} preguntas"
        if failed:
            msg += f"  (¡{failed} sin bloque 'Alternativas:/Respuesta:'!)"
        print(msg)
    print(f"OK -> {out_dir}/questions_seedNN.json")


if __name__ == "__main__":
    main()
