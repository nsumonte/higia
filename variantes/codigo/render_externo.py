#!/usr/bin/env python3
"""Renderiza los conjuntos del arnés para un modelo EXTERNO.

Un modelo de fuera no tiene el canal de razonamiento del proyecto: se usa su
propia `chat_template` y NO se abre ningún canal. La respuesta se obtiene igual
que siempre, por elicitacion (`\\n\\nRespuesta: (` sobre la generacion), asi que
el prompt no necesita pedir la letra.

Reescribe SOLO el campo `prompt`; el resto de campos se copian. La seleccion de
items esta verificada y reconstruirla abriria la puerta a que cambie.

Uso:
  python3 tools/render_externo.py --repo google/medgemma-27b-it --prefijo mg27 \
      --conjuntos preguntas preguntas_shuffle ... medqa_es ...
"""
import argparse, json, os, sys

ABRE = {"ninguna": "", "native": "<think>\n", "markdown": "## Thinking\n\n"}


def cuerpo_de(p):
    for ini, fin in (("<|im_start|>user\n", "<|im_end|>"),
                     ("<|start_header_id|>user<|end_header_id|>\n\n", "<|eot_id|>")):
        if ini in p and fin in p.split(ini, 1)[1]:
            return p.split(ini, 1)[1].split(fin, 1)[0]
    raise ValueError("no reconozco el formato del prompt de entrada")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--prefijo", required=True)
    ap.add_argument("--apertura", default="ninguna", choices=sorted(ABRE))
    ap.add_argument("--conjuntos", nargs="+", required=True)
    ap.add_argument("--prompts_dir", default="prompts")
    ap.add_argument("--plantilla_de", default=None,
                    help="tomar la chat_template de OTRO repo. Para modelos que "
                         "SI son instruct pero no publican la plantilla (p.ej. "
                         "OpenBioLLM-8B, que es Llama-3-Instruct y su README "
                         "documenta ese formato). Queda registrado de donde sale.")
    ap.add_argument("--sin_plantilla", action="store_true",
                    help="modelo BASE sin chat_template: se emite el texto crudo. "
                         "El numero resultante es un SUELO zero-shot.")
    a = ap.parse_args()

    os.environ.setdefault("HF_HOME", "/data/hf_cache")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.repo, trust_remote_code=True)
    if a.plantilla_de:
        prestada = AutoTokenizer.from_pretrained(a.plantilla_de, trust_remote_code=True)
        if prestada.chat_template is None:
            sys.exit(f"✗ {a.plantilla_de} tampoco tiene chat_template")
        tok.chat_template = prestada.chat_template
        print(f"  · plantilla prestada de {a.plantilla_de}")
    if tok.chat_template is None and not a.sin_plantilla:
        sys.exit(f"✗ {a.repo} no tiene chat_template: no se puede renderizar sin "
                 f"inventarse el formato con el que fue entrenado. Si es un modelo "
                 f"BASE (no instruct), pasa --sin_plantilla y reporta el numero "
                 f"como SUELO, no como comparacion justa contra un instruct.")

    for c in a.conjuntos:
        ent = None
        for cand in (f"{c}_formatted.json", f"{c}_original_formatted.json"):
            if os.path.exists(os.path.join(a.prompts_dir, cand)):
                ent = os.path.join(a.prompts_dir, cand); break
        if ent is None:
            print(f"  ✗ no encuentro prompts para {c}"); continue
        items = json.load(open(ent, encoding="utf-8"))
        for it in items:
            cuerpo = cuerpo_de(it["prompt"])
            it["prompt"] = (cuerpo + "\n\n" if a.sin_plantilla else
                            tok.apply_chat_template(
                                [{"role": "user", "content": cuerpo}],
                                tokenize=False, add_generation_prompt=True)
                            ) + ABRE[a.apertura]
        sal = os.path.join(a.prompts_dir, f"{a.prefijo}_{c}_formatted.json")
        json.dump(items, open(sal, "w", encoding="utf-8"), ensure_ascii=False)
        # verificacion: mismo n y misma clave
        orig = json.load(open(ent, encoding="utf-8"))
        assert len(orig) == len(items), f"{c}: cambio el numero de items"
        assert all(o["correct_letter"] == n["correct_letter"]
                   for o, n in zip(orig, items)), f"{c}: cambio alguna clave"
        print(f"  ✓ {c}: {len(items)} -> {sal}")
    print(f"\n  cierre del prompt: {items[0]['prompt'][-60:]!r}")


if __name__ == "__main__":
    main()
