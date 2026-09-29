#!/usr/bin/env python3
"""
Regenera el campo `prompt` de los MCQ para que coincida con CÓMO se entrenó cada modelo.
Ahora soporta una instrucción de idioma opcional vía variable de entorno LANG_INSTRUCTION,
que se añade al final del contenido del usuario (antes del <|im_end|>).

  LANG_INSTRUCTION="Responde en español."  -> instrucción en español
  LANG_INSTRUCTION="Answer in Spanish."    -> instrucción en inglés
  (sin la variable / vacía)                 -> sin instrucción (comportamiento original)

Estilos: --style salamandra | qwen  (qwen requiere --model).
"""
import argparse
import json
import os

SYSTEM_DEFAULT = "Eres un asistente médico experto. Responde de forma precisa y razonada."
ASSISTANT_OPEN = "## Thinking\n\n"
LANG_INSTRUCTION = os.environ.get("LANG_INSTRUCTION", "").strip()


def build_user_content(item):
    stem = item["stem"].strip()
    opts = item["options"]
    lines = [stem, "", "Alternativas:"]
    for letter in ["a", "b", "c", "d", "e"]:
        if letter in opts:
            lines.append(f"{letter}) {opts[letter]}")
    if LANG_INSTRUCTION:
        lines.append("")
        lines.append(LANG_INSTRUCTION)
    return "\n".join(lines)


def prompt_salamandra(uc, system_prompt):
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{uc}<|im_end|>\n"
        f"<|im_start|>assistant\n{ASSISTANT_OPEN}"
    )


def prompt_qwen_nothink(uc, system_prompt):
    # ChatML a mano, SIN <think> (replica enable_thinking=False de vLLM).
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{uc}<|im_end|>\n"
        f"<|im_start|>assistant\n{ASSISTANT_OPEN}"
    )


def prompt_qwen(uc, tokenizer):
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
    ap.add_argument("--style", required=True, choices=["salamandra", "qwen", "qwen_nothink"])
    ap.add_argument("--model", default=None, help="repo/tokenizer (obligatorio para --style qwen)")
    ap.add_argument("--system_prompt", default=SYSTEM_DEFAULT)
    args = ap.parse_args()

    print(f"LANG_INSTRUCTION = {LANG_INSTRUCTION!r}")
    data = json.load(open(args.inp, encoding="utf-8"))
    tok = None
    if args.style == "qwen":
        if not args.model:
            raise SystemExit("--style qwen requiere --model.")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    out = []
    for item in data:
        uc = build_user_content(item)
        if args.style == "salamandra":
            item["prompt"] = prompt_salamandra(uc, args.system_prompt)
        elif args.style == "qwen_nothink":
            item["prompt"] = prompt_qwen_nothink(uc, args.system_prompt)
        else:
            item["prompt"] = prompt_qwen(uc, tok)
        out.append(item)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"✓ {len(out)} prompts ({args.style}) -> {args.out}")
    print("--- ejemplo [0] ---")
    print(out[0]["prompt"])


if __name__ == "__main__":
    main()