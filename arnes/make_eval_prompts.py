#!/usr/bin/env python3
"""
Regenera el campo `prompt` de los MCQ para que coincida con CÓMO se entrenó cada
modelo v3 (ChatML + apertura con "## Thinking", no "<think>"). Mantiene el resto de
campos (question_id, stem, options, correct_letter, answer_text, format) intactos, y
el CONTENIDO del usuario es idéntico entre estilos -> comparación justa.

Estilos:
  --style salamandra : <|im_start|>system\\n{sys}<|im_end|>\\n
                       <|im_start|>user\\n{uc}<|im_end|>\\n
                       <|im_start|>assistant\\n## Thinking\\n\\n
  --style qwen       : usa el chat_template propio del tokenizer (como en el
                       entrenamiento con prompt_style=auto) + "## Thinking\\n\\n".

Uso:
  # Salamandra
  python tools/make_eval_prompts.py \
      --in  ~/higia-uq/data/questions_mcq_qwen_formatted.json \
      --out ~/higia-uq/data/questions_mcq_salamandra_v3_formatted.json \
      --style salamandra

  # Qwen v3 (matcheado a su entrenamiento)
  python tools/make_eval_prompts.py \
      --in  ~/higia-uq/data/questions_mcq_qwen_formatted.json \
      --out ~/higia-uq/data/questions_mcq_qwen_v3_formatted.json \
      --style qwen --model Qwen/Qwen3.5-9B
"""
import argparse
import json

SYSTEM_DEFAULT = "Eres un asistente médico experto. Responde de forma precisa y razonada."
ASSISTANT_OPEN = "## Thinking\n\n"   # análogo al <think>, pero es lo que vieron los v3


def build_user_content(item):
    # Contenido idéntico para ambos estilos (solo cambia el envoltorio).
    stem = item["stem"].strip()
    opts = item["options"]
    lines = [stem, "", "Alternativas:"]
    for letter in ["a", "b", "c", "d", "e"]:
        if letter in opts:
            lines.append(f"{letter}) {opts[letter]}")
    return "\n".join(lines)


def prompt_salamandra(uc, system_prompt):
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{uc}<|im_end|>\n"
        f"<|im_start|>assistant\n{ASSISTANT_OPEN}"
    )


def prompt_qwen(uc, tokenizer):
    # Replica EXACTAMENTE el render del entrenamiento (get_prompt usaba
    # jinja2.Template(tokenizer.chat_template).render(...), NO apply_chat_template).
    # apply_chat_template dispara el "modo thinking" de Qwen e inyecta <think>, que
    # el modelo NO vio en SFT -> desajuste. Con jinja directo replicamos el prefijo real.
    from jinja2 import Template
    tmpl = Template(tokenizer.chat_template)
    base = tmpl.render(
        messages=[{"role": "user", "content": uc}],
        bos_token=tokenizer.bos_token,
        eos_token=tokenizer.eos_token,
        add_generation_prompt=True,
    )
    return base + ASSISTANT_OPEN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--style", required=True, choices=["salamandra", "qwen"])
    ap.add_argument("--model", default=None, help="repo/tokenizer (obligatorio para --style qwen)")
    ap.add_argument("--system_prompt", default=SYSTEM_DEFAULT)
    args = ap.parse_args()

    data = json.load(open(args.inp, encoding="utf-8"))

    tok = None
    if args.style == "qwen":
        if not args.model:
            raise SystemExit("--style qwen requiere --model (p.ej. Qwen/Qwen3.5-9B o el repo v3).")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    out = []
    for item in data:
        uc = build_user_content(item)
        if args.style == "salamandra":
            item["prompt"] = prompt_salamandra(uc, args.system_prompt)
        else:
            item["prompt"] = prompt_qwen(uc, tok)
        out.append(item)

    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"✓ {len(out)} prompts ({args.style}) -> {args.out}")
    print("--- ejemplo [0] ---")
    print(out[0]["prompt"])


if __name__ == "__main__":
    main()