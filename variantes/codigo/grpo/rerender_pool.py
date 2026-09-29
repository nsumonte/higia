#!/usr/bin/env python3
"""Re-renderiza el campo `prompt` de un pool de GRPO para otra familia de modelo.

POR QUE ESTO Y NO RECONSTRUIR EL POOL. `build_grpo_pool.py` hace muestreo con
semillas, filtros de contaminacion y cuotas (NOTA al 0.30 %, 15 % con
abstencion, held-out reservado). Todo eso esta verificado sobre `pool_v1.jsonl`
—0 solapes contra los seis conjuntos del arnes— y reconstruirlo abriria la
puerta a que cambie. Lo unico especifico del modelo es el RENDER: el resto de
campos se copian byte a byte.

El cuerpo del mensaje de usuario se extrae del prompt existente, no se
reconstruye, para que la instruccion sea literalmente la misma.

Uso:
  python3 grpo/rerender_pool.py --entrada /data/grpo/pool_v1.jsonl \
      --salida /data/grpo/pool_v1_llama.jsonl \
      --repo nsumonte/higia-llama3.1-8b-medical-es-v2 --formato markdown
"""
import argparse, json, os, sys

# El prompt termina abriendo el canal de razonamiento, igual que el prefijo
# supervisado: si el modelo tuvo que emitir la marca en entrenamiento, aqui se
# le da abierta y no gasta tokens ni riesgo en reproducirla.
APERTURA = {"native": "<think>\n", "markdown": "## Thinking\n\n", "ninguna": ""}


def cuerpo_de(prompt):
    """Saca el mensaje de usuario del prompt ya renderizado (ChatML de Qwen)."""
    if "<|im_start|>user\n" in prompt and "<|im_end|>" in prompt:
        return prompt.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
    raise ValueError("el prompt de entrada no tiene el ChatML esperado")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", default="/data/grpo/pool_v1.jsonl")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--formato", default="markdown", choices=sorted(APERTURA))
    ap.add_argument("--tambien_heldout", action="store_true",
                    help="re-renderiza tambien <entrada>.heldout.jsonl")
    a = ap.parse_args()

    os.environ.setdefault("HF_HOME", "/data/hf_cache")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.repo)
    if tok.chat_template is None:
        sys.exit(f"✗ {a.repo} no tiene chat_template: no se puede renderizar "
                 f"sin inventarse el formato de entrenamiento.")

    def convertir(ent, sal):
        n = 0
        with open(ent, encoding="utf-8") as f, open(sal, "w", encoding="utf-8") as g:
            for linea in f:
                if not linea.strip():
                    continue
                r = json.loads(linea)
                cuerpo = cuerpo_de(r["prompt"])
                base = tok.apply_chat_template(
                    [{"role": "user", "content": cuerpo}],
                    tokenize=False, add_generation_prompt=True)
                r["prompt"] = base + APERTURA[a.formato]
                g.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
        return n

    n = convertir(a.entrada, a.salida)
    print(f"✓ {n} prompts -> {a.salida}")

    if a.tambien_heldout:
        ho_e = a.entrada.replace(".jsonl", ".heldout.jsonl")
        if os.path.exists(ho_e):
            ho_s = a.salida.replace(".jsonl", ".heldout.jsonl")
            print(f"✓ {convertir(ho_e, ho_s)} held-out -> {ho_s}")

    # --- verificacion: solo cambia `prompt` -----------------------------------
    import itertools
    with open(a.entrada, encoding="utf-8") as f, open(a.salida, encoding="utf-8") as g:
        for i, (le, ls) in enumerate(itertools.islice(zip(f, g), 500)):
            re_, rs = json.loads(le), json.loads(ls)
            if {k: v for k, v in re_.items() if k != "prompt"} != \
               {k: v for k, v in rs.items() if k != "prompt"}:
                sys.exit(f"✗ el registro {i} cambio en algo que no es `prompt`")
            if cuerpo_de(re_["prompt"]) not in rs["prompt"]:
                sys.exit(f"✗ el registro {i} perdio el cuerpo del mensaje")
    print("  ✓ verificado sobre 500 registros: solo cambia `prompt`, "
          "y el cuerpo del mensaje sobrevive entero")


if __name__ == "__main__":
    main()
