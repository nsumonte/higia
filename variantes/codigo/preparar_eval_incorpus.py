#!/usr/bin/env python3
"""
preparar_eval_incorpus.py — convierte eval_incorpus.jsonl al formato del arnes.
==============================================================================
QUE MIDE ESTE SET
5394 MCQ generados desde abstracts de PubMed. Sus propiedades, medidas:

  - 0 enunciados en comun con corpus_v7 ni con EUNACOM: held-out limpio.
  - **94.5% son sobre abstracts que el modelo SI vio** en entrenamiento, via
    los 46 128 registros de PubMed de v7. O sea: mismos hechos, preguntas
    distintas. Es el test de si la inyeccion de conocimiento funciono.
  - 299 son sobre abstracts NO vistos -> control interno dentro del mismo set.
  - clave sesgada: A=59% (3179/5394).
  - el 29.2% de las preguntas las genero `qwen/qwen3.5-9b`, que es el propio
    modelo base. Eso favorece al base: un modelo tiende a poder responder lo
    que el mismo formulo. Se conserva `modelo` para poder estratificar.

POR QUE DOS VERSIONES
`--barajar` produce la version con las alternativas permutadas por item
(deterministica). Es la medicion defendible: con A=59%, cualquier tendencia
posicional inflaria el resultado. La version sin barajar se genera tambien
porque la DIFERENCIA entre ambas mide precisamente ese sesgo, y no cuesta nada.

Uso:
  python3 tools/preparar_eval_incorpus.py --model Qwen/Qwen3.5-9B
"""
import argparse
import json
import os
import random

LETRAS = "abcde"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", default="/home/nvidia/eval_incorpus.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--prompts_dir", default="prompts")
    ap.add_argument("--semilla", type=int, default=42)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from jinja2 import Template
    tok = AutoTokenizer.from_pretrained(args.model, token=os.environ.get("HF_TOKEN"))
    tmpl = Template(tok.chat_template)

    R = [json.loads(l) for l in open(args.entrada) if l.strip()]
    print(f">>> {len(R)} items")

    for barajar in (True, False):
        pref = "incorpus" if barajar else "incorpusNS"
        rng = random.Random(args.semilla)
        items, dist = [], {}
        for i, r in enumerate(R):
            ops_orig = r["alternativas"]
            claves = sorted(ops_orig)
            if barajar:
                rng2 = random.Random(args.semilla * 100003 + i)
                rng2.shuffle(claves)
            ops, corr = {}, None
            for j, k in enumerate(claves):
                if j >= len(LETRAS):
                    break
                ops[LETRAS[j]] = str(ops_orig[k]).strip()
                if k == r["correcta"]:
                    corr = LETRAS[j]
            if corr is None:
                continue
            dist[corr] = dist.get(corr, 0) + 1
            lineas = [str(r["enunciado"]).strip(), "", "Alternativas:"]
            for l in LETRAS:
                if l in ops:
                    lineas.append(f"{l}) {ops[l]}")
            uc = "\n".join(lineas)
            prompt = tmpl.render(
                messages=[{"role": "user", "content": uc}],
                bos_token=tok.bos_token, eos_token=tok.eos_token,
                add_generation_prompt=True)
            if not prompt.endswith("<think>\n"):
                raise SystemExit("✗ el prompt no termina en '<think>\\n': el "
                                 "formato no coincide con el entrenamiento")
            items.append({
                "question_id": f"IC_{i:05d}",
                "parent_numero": i,
                "especialidad": r.get("especialidad", ""),
                "stem": str(r["enunciado"]).strip(),
                "options": ops,
                "correct_letter": corr,
                "prompt": prompt,
                "doi": r.get("doi"),
                "modelo_generador": r.get("modelo"),
            })
        n = sum(dist.values())
        print(f"  {pref:11s} {len(items)} items · clave: " +
              "  ".join(f"{k}={dist.get(k,0)} ({dist.get(k,0)/n:.0%})" for k in LETRAS))
        d1 = f"{args.prompts_dir}/{pref}_original_formatted.json"
        json.dump(items, open(d1, "w"), ensure_ascii=False, indent=1)
        # el mcq_*.json que consumen las herramientas de analisis
        d2 = f"{args.prompts_dir}/mcq_{pref}_original.json"
        json.dump([{k: v for k, v in q.items() if k != "prompt"} for q in items],
                  open(d2, "w"), ensure_ascii=False, indent=1)
        print(f"               -> {d1}")


if __name__ == "__main__":
    main()
