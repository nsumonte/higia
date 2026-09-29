#!/usr/bin/env python3
"""
render_prompts.py — construye los prompts y VERIFICA que calcen con el SFT.
===========================================================================
El problema que resuelve: `make_eval_prompts.py` del harness compartido
renderiza la plantilla sin pasar `enable_thinking`, y la plantilla de Qwen3.5
entonces emite solo `<think>\\n` para el prompt de generación. Pero el
entrenamiento, al renderizar el mensaje del asistente completo, emite
`<think>\\n\\n</think>\\n\\n` antes del contenido. Resultado: en evaluación el
bloque `<think>` **nunca se cierra** y el modelo queda fuera de distribución.

    entrenamiento : assistant\\n<think>\\n\\n</think>\\n\\n## Thinking\\n\\n...
    eval (roto)   : assistant\\n<think>\\n## Thinking\\n\\n
    eval (arreglado, enable_thinking=False) : idéntico al entrenamiento

En vez de confiar en que el render sea correcto, este script **reconstruye el
prefijo real del entrenamiento** con la misma lógica del trainer
(`get_response` + plantilla jinja) y aborta si el prompt no coincide byte a
byte. La verificación es más fuerte que reusar el script compartido, que de
hecho es el que está mal.

Uso:
  python3 tools/render_prompts.py --model <repo_o_ckpt>
  python3 tools/render_prompts.py --model <ckpt> --condiciones original noto
"""
import argparse
import glob
import json
import os

import rutas

SYSTEM_DEFAULT = ("Eres un asistente médico experto. "
                  "Responde de forma precisa y razonada.")

# Sufijo que se le añade al prompt de generación para dejar el bloque de
# razonamiento abierto donde el entrenamiento lo dejaba.
#
#   markdown: la plantilla, con enable_thinking=False, cierra el canal nativo
#             vacío ("<think>\n\n</think>\n\n") y el razonamiento empieza en la
#             sección markdown, que hay que abrir a mano.
#   native  : la plantilla ya deja "<think>\n" abierto, que es exactamente
#             donde empieza el razonamiento. No hay nada que añadir.
APERTURA = {"markdown": "## Thinking\n\n", "native": ""}


def prefijo_entrenamiento(tmpl, tok, pregunta, system_prompt, formato):
    """Reconstruye el prefijo EXACTO que el modelo vio en SFT.

    Replica `Train_dataset.get_prompt`: renderiza el par completo
    usuario/asistente con la plantilla y corta justo donde empieza el
    razonamiento, usando una marca centinela en lugar del CoT.
    """
    marca = "@@@COT@@@"
    if formato == "native":
        respuesta = f"<think>\n{marca}\n</think>\n\nX"
    else:
        respuesta = f"## Thinking\n\n{marca}\n\n## Final Response\n\nX"
    full = tmpl.render(
        messages=[{"role": "user", "content": pregunta},
                  {"role": "assistant", "content": respuesta}],
        bos_token=tok.bos_token, eos_token=tok.eos_token,
        system_message=system_prompt, add_generation_prompt=False,
    )
    i = full.find(marca)
    if i < 0:
        raise SystemExit("✗ no pude reconstruir el prefijo de entrenamiento: "
                         "la plantilla no dejó la marca donde se esperaba")
    return full[:i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="repo o checkpoint del tokenizer")
    ap.add_argument("--prompts_dir", default=str(rutas.PROMPTS))
    ap.add_argument("--condiciones", nargs="*", default=rutas.CONDICIONES)
    ap.add_argument("--system_prompt", default=SYSTEM_DEFAULT)
    ap.add_argument("--prefijo_salida", default="preguntas",
                    help="prefijo de los archivos; usa otro para no pisar los existentes")
    ap.add_argument("--formato", choices=["markdown", "native"], default="markdown",
                    help="DEBE coincidir con el --response_format del entrenamiento")
    ap.add_argument("--sin_enable_thinking", action="store_true",
                    help="reproduce el prompt ROTO del harness compartido, para el A/B")
    args = ap.parse_args()

    from jinja2 import Template
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, token=os.environ.get("HF_TOKEN"))
    if not tok.chat_template:
        raise SystemExit("✗ el tokenizer no trae chat_template")
    tmpl = Template(tok.chat_template)

    # --- verificación de una sola vez, con una pregunta de prueba ---
    apertura = APERTURA[args.formato]
    esperado = prefijo_entrenamiento(tmpl, tok, "PRUEBA", args.system_prompt, args.formato)
    kw = dict(bos_token=tok.bos_token, eos_token=tok.eos_token,
              system_message=args.system_prompt, add_generation_prompt=True)
    # En markdown hay que forzar enable_thinking=False para que la plantilla
    # CIERRE el canal nativo vacío, como hacía el entrenamiento. En native el
    # canal debe quedar ABIERTO, que es el default de la plantilla.
    if args.formato == "markdown" and not args.sin_enable_thinking:
        kw["enable_thinking"] = False
    obtenido = tmpl.render(messages=[{"role": "user", "content": "PRUEBA"}], **kw) + apertura

    print("prefijo del ENTRENAMIENTO :", repr(esperado[esperado.index("assistant"):]))
    print("prompt de EVALUACIÓN      :", repr(obtenido[obtenido.index("assistant"):]))
    if obtenido == esperado:
        print("✓ calzan byte a byte\n")
    else:
        msg = ("✗ el prompt de evaluación NO calza con el prefijo del entrenamiento.\n"
               "  El modelo va a recibir un contexto que no vio en SFT.")
        if args.sin_enable_thinking:
            print(msg + "\n  (esperado: estás usando --sin_enable_thinking a propósito)\n")
        else:
            raise SystemExit(msg)

    # --- render de cada condición ---
    for cond in args.condiciones:
        origen = f"{args.prompts_dir}/mcq_{cond}.json"
        if not os.path.isfile(origen):
            print(f"  ⚠ falta {origen}, se salta {cond}")
            continue
        items = json.load(open(origen))
        for q in items:
            lineas = [q["stem"].strip(), "", "Alternativas:"]
            for l in "abcde":
                if l in q["options"]:
                    lineas.append(f"{l}) {q['options'][l]}")
            uc = "\n".join(lineas)
            q["prompt"] = tmpl.render(messages=[{"role": "user", "content": uc}], **kw) + apertura
        destino = f"{args.prompts_dir}/{args.prefijo_salida}_{cond}_formatted.json"
        with open(destino, "w") as out:
            json.dump(items, out, ensure_ascii=False, indent=2)
        print(f"  ✓ {cond:16s} {len(items):5d} prompts -> {destino}")


if __name__ == "__main__":
    main()
