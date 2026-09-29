#!/usr/bin/env python3
"""
Corrige generation_config.json de un checkpoint Qwen para evitar el bucle de
repetición degenerado detectado en qwen_v1 (eos_token_id=248044 pero el modelo
emite <|im_end|>=248046, así que la generación nunca paraba).

Esto NO afecta al entrenamiento; es para cuando generes/evalúes con el modelo.

Uso:
    python tools/fix_qwen_generation_config.py /ruta/al/checkpoint/tfmr
"""
import json
import os
import sys


def fix(path):
    cfg_path = os.path.join(path, "generation_config.json")
    tok_path = os.path.join(path, "tokenizer_config.json")

    # Resolver el id de <|im_end|> desde el tokenizer si es posible.
    im_end_id = None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    except Exception as e:
        print(f"  (aviso) no pude resolver <|im_end|> vía tokenizer: {e}")

    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)

    eos = cfg.get("eos_token_id", [])
    if isinstance(eos, int):
        eos = [eos]
    eos = list(eos)

    if im_end_id is not None and im_end_id not in eos:
        eos.append(im_end_id)

    cfg["eos_token_id"] = eos
    # Buenas prácticas anti-bucle en muestreo:
    cfg.setdefault("repetition_penalty", 1.05)

    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print(f"✓ generation_config.json actualizado en {path}")
    print(f"  eos_token_id = {eos}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    fix(sys.argv[1])
