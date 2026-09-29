#!/usr/bin/env python3
"""Re-renderiza el campo `prompt` de un fichero `*_formatted.json` del arnes
para otra familia de modelo.

Mismo criterio que `grpo/rerender_pool.py`: la SELECCION de items esta
verificada (0 solapes contra el corpus, splits, recortes de MedXpertQA a 5
opciones) y reconstruirla abriria la puerta a que cambie. Lo unico especifico
del modelo es el render, asi que se reescribe `prompt` y se copia el resto.

Con los prompts equivocados la evaluacion NO falla: MIDE MAL. El prompt de
Qwen termina en `<think>\\n` y un Llama nunca vio esa marca.

Uso:
  python3 tools/rerender_bench.py --repo /data/grpo/modelos/higia_llama_v2 \\
      --formato markdown --prefijo llama \\
      --conjuntos medqa_es medbullets_es medxpertqa_es peru22 careqa
"""
import argparse, json, os, sys

APERTURA = {"native": "<think>\n", "markdown": "## Thinking\n\n", "ninguna": ""}


def cuerpo_de(prompt):
    if "<|im_start|>user\n" in prompt and "<|im_end|>" in prompt:
        return prompt.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
    raise ValueError("el prompt de entrada no tiene el ChatML esperado")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--formato", default="markdown", choices=sorted(APERTURA))
    ap.add_argument("--prefijo", required=True, help="prefijo de salida")
    ap.add_argument("--conjuntos", nargs="+", required=True)
    ap.add_argument("--prompts_dir", default="prompts")
    a = ap.parse_args()

    os.environ.setdefault("HF_HOME", "/data/hf_cache")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.repo)
    if tok.chat_template is None:
        sys.exit(f"✗ {a.repo} no tiene chat_template")

    for c in a.conjuntos:
        ent = os.path.join(a.prompts_dir, f"{c}_original_formatted.json")
        if not os.path.exists(ent):
            print(f"  ✗ no existe {ent}"); continue
        items = json.load(open(ent, encoding="utf-8"))
        for it in items:
            cuerpo = cuerpo_de(it["prompt"])
            it["prompt"] = tok.apply_chat_template(
                [{"role": "user", "content": cuerpo}],
                tokenize=False, add_generation_prompt=True) + APERTURA[a.formato]
        sal = os.path.join(a.prompts_dir, f"{a.prefijo}_{c}_original_formatted.json")
        json.dump(items, open(sal, "w", encoding="utf-8"), ensure_ascii=False)

        # verificacion: mismo n, misma clave, y el cuerpo sobrevive
        orig = json.load(open(ent, encoding="utf-8"))
        assert len(orig) == len(items), f"{c}: cambio el numero de items"
        for o, n in zip(orig[:200], items[:200]):
            assert o["correct_letter"] == n["correct_letter"], f"{c}: cambio la clave"
            assert cuerpo_de(o["prompt"]) in n["prompt"], f"{c}: se perdio el cuerpo"
        print(f"  ✓ {c}: {len(items)} -> {sal}")


if __name__ == "__main__":
    main()
