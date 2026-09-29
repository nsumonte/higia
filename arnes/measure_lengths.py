#!/usr/bin/env python3
"""
Mide la distribución de longitudes (en tokens) del dataset con el MISMO formato
de entrenamiento. Soporta --prompt_style para modelos base sin chat_template
(p.ej. salamandra: usa plantilla propia con EOS nativo).

Uso:
    python tools/measure_lengths.py --model Qwen/Qwen3.5-9B --data data/x.json                 # auto (ChatML)
    python tools/measure_lengths.py --model BSC-LT/salamandra-7b --data data/x.json --prompt_style salamandra
"""
import argparse, json
import numpy as np
from transformers import AutoTokenizer
from jinja2 import Template

SALAMANDRA_TEMPLATE = (
    "{{ '<|im_start|>system\n' + system_message + '<|im_end|>\n' }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}"
    "{{ '<|im_start|>user\n' + message['content'] + '<|im_end|>\n' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ '<|im_start|>assistant\n' + message['content'] + '<|im_end|>' }}"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


def build_response(da):
    if da.get("Razonamiento_Complejo"):
        return "## Thinking\n\n{}\n\n## Final Response\n\n{}".format(
            da["Razonamiento_Complejo"], da["Respuesta"])
    return da["Respuesta"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--prompt_style", default="auto", choices=["auto", "salamandra"])
    ap.add_argument("--sample", type=int, default=0)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if args.prompt_style == "salamandra":
        tmpl = Template(SALAMANDRA_TEMPLATE)
    else:
        if not tok.chat_template:
            raise SystemExit("El tokenizer no trae chat_template; usa --prompt_style salamandra.")
        tmpl = Template(tok.chat_template)

    data = json.load(open(args.data, encoding="utf-8"))
    data = [d for d in data if "Pregunta" in d and "Respuesta" in d]
    if args.sample and args.sample < len(data):
        import random; random.seed(0); data = random.sample(data, args.sample)

    lens = []
    for da in data:
        full = tmpl.render(
            messages=[{"role": "user", "content": da["Pregunta"]},
                      {"role": "assistant", "content": build_response(da)}],
            bos_token=tok.bos_token or "", eos_token=tok.eos_token or "",
            system_message="Eres un asistente médico experto. Responde de forma precisa y razonada.",
            add_generation_prompt=False)
        lens.append(len(tok.encode(full, add_special_tokens=False)))

    lens = np.array(lens)
    print(f"\nModelo: {args.model} | prompt_style: {args.prompt_style}")
    print(f"Ejemplos: {len(lens):,}")
    for p in [50, 90, 95, 99, 99.9]:
        print(f"  p{p:<4}: {int(np.percentile(lens, p)):>6} tokens")
    print(f"  max  : {int(lens.max()):>6} tokens")
    for cap in [1536, 2048, 2560, 3072, 4096]:
        pct = 100.0 * (lens > cap).mean()
        print(f"  con max_seq_len={cap}: se truncaría {pct:5.2f}% de los ejemplos")


if __name__ == "__main__":
    main()