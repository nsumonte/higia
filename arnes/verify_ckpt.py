#!/usr/bin/env python3
"""
verify_ckpt.py
==============
Smoke de generacion sobre un checkpoint guardado. Responde las dos preguntas
que ya te costaron tiempo antes:

  1. El modelo PARA solo? (el problema de Salamandra con finished:false)
  2. Respeta el formato "## Thinking / ## Final Response" del entrenamiento?

Renderiza el prompt con jinja sobre tokenizer.chat_template, igual que el
trainer — NO usa apply_chat_template, que en Qwen dispara el modo thinking e
inyecta <think>, un token que el modelo nunca vio en SFT.

Uso:
  python tools/verify_ckpt.py --ckpt /data/higia_train/ckpts/<exp>/checkpoint-0-XXXX/tfmr
"""

import argparse

import torch
from jinja2 import Template
from transformers import AutoModelForCausalLM, AutoTokenizer

PREGUNTAS = [
    "Paciente de 62 anos, diabetico tipo 2, consulta por disnea progresiva de 3 "
    "semanas y edema de extremidades inferiores. Al examen: crepitos bibasales, "
    "ingurgitacion yugular. Cual es el examen inicial mas adecuado?\n"
    "A) Radiografia de torax\nB) Ecocardiograma\nC) Espirometria\nD) TAC de torax\n\n"
    "Responde indicando la alternativa correcta.",
    "Cual es el mecanismo de accion de la metformina?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    print(f"Cargando {a.ckpt} ...")
    tok = AutoTokenizer.from_pretrained(a.ckpt, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.ckpt, trust_remote_code=True, torch_dtype=torch.bfloat16,
    ).to(a.device)
    model.eval()

    eos = model.generation_config.eos_token_id
    print(f"  generation_config.eos_token_id = {eos}")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    print(f"  <|im_end|> id = {im_end}")
    eos_list = eos if isinstance(eos, list) else [eos]
    if im_end is not None and im_end not in eos_list:
        print("  ADVERTENCIA: <|im_end|> NO esta en eos_token_id. "
              "Riesgo de bucle infinito al evaluar.")

    if not tok.chat_template:
        raise SystemExit("El tokenizer del checkpoint no trae chat_template.")
    tmpl = Template(tok.chat_template)

    n_ok = 0
    for i, q in enumerate(PREGUNTAS, 1):
        prompt = tmpl.render(
            messages=[{"role": "user", "content": q}],
            bos_token=tok.bos_token,
            eos_token=tok.eos_token,
            system_message="Eres un asistente medico experto. Responde de forma precisa y razonada.",
            add_generation_prompt=True,
        )
        ids = tok(prompt, return_tensors="pt").to(a.device)
        with torch.no_grad():
            out = model.generate(
                **ids,
                max_new_tokens=a.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        gen_ids = out[0][ids["input_ids"].shape[1]:]
        text = tok.decode(gen_ids, skip_special_tokens=True)

        n_gen = len(gen_ids)
        finished = n_gen < a.max_new_tokens
        has_final = "## Final Response" in text

        print("\n" + "=" * 64)
        print(f"  PREGUNTA {i}")
        print("=" * 64)
        print(text[:1500])
        print("-" * 64)
        print(f"  tokens generados : {n_gen} / {a.max_new_tokens}")
        print(f"  finished         : {finished}"
              f"{'' if finished else '   <-- se corto por limite, NO paro solo'}")
        print(f"  ## Final Response: {has_final}")

        if finished and has_final:
            n_ok += 1

    print("\n" + "=" * 64)
    print(f"  RESULTADO: {n_ok}/{len(PREGUNTAS)} respuestas paran solas y con formato")
    print("=" * 64)
    if n_ok < len(PREGUNTAS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
