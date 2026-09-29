#!/usr/bin/env python3
"""
gen_replay_onpolicy.py — genera el replay on-policy para el CONTROL DE RECETA.
==============================================================================
LA PREGUNTA QUE RESPONDE
v7 queda 1.11 puntos por debajo del base (5/5 semillas, t=-8.5), y el analisis
de flips consistentes dice que es drift generico difuso —10 regresiones y 2
ganancias repartidas uniformemente por especialidad— y no daño concentrado.

Quedan dos explicaciones y hay que separarlas:

  (a) EL DATO. El corpus enseña algo que aleja al modelo.
  (b) LA RECETA. El propio procedimiento de entrenamiento degrada, por
      plantilla, tokens especiales, normalizacion, LR, lo que sea.

El control: entrenar con las RESPUESTAS DEL PROPIO BASE. Si el trainer es
correcto, entrenar un modelo sobre su propia politica es casi un no-op (la KL
objetivo es cero) y el resultado deberia quedarse en 0.8804 ± ruido. Si baja
~1.5 puntos, el problema es la receta y ningun corpus lo va a arreglar.

DECODIFICACION GREEDY, a proposito
Se muestrea con temperature=0, que es la moda de la politica y ademas
exactamente como se evalua. Con muestreo a temperatura el target seria una
muestra de la cola y el argumento del "no-op" se debilita.

NO hay rejection sampling: no hay respuesta de referencia contra la que filtrar,
y no la queremos — el objetivo no es que acierte, es que reproduzca su propia
distribucion.

Uso:
  python3 tools/gen_replay_onpolicy.py --n 20000 --salida gen/replay_onpolicy.jsonl
"""
import argparse
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuente", default="/home/nvidia/higia/shared/data/corpus_v4_limpio.json",
                    help="de aqui salen los PROMPTS (las preguntas). Las "
                         "respuestas del corpus se descartan: el target es lo "
                         "que responde el base.")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--modelo", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--max_tokens", type=int, default=3000)
    ap.add_argument("--max_num_seqs", type=int, default=256)
    ap.add_argument("--gpu_util", type=float, default=0.85)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--shard", default="0/1",
                    help="i/N: reparto data-parallel, un modelo por GPU. El "
                         "muestreo de los n prompts se hace ANTES de repartir, "
                         "con la misma semilla, para que los shards sean "
                         "disjuntos y cubran exactamente el mismo conjunto.")
    args = ap.parse_args()

    datos = json.load(open(args.fuente))
    rng = random.Random(args.semilla)
    rng.shuffle(datos)
    sel = [d for d in datos if (d.get("Pregunta") or "").strip()][:args.n]
    si, sn = (int(x) for x in args.shard.split("/"))
    if sn > 1:
        sel = [d for i, d in enumerate(sel) if i % sn == si]
    print(f">>> shard {si}/{sn}: {len(sel)} prompts de {args.fuente}", flush=True)

    from transformers import AutoTokenizer
    from jinja2 import Template
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(args.modelo, token=os.environ.get("HF_TOKEN"))
    tmpl = Template(tok.chat_template)

    prompts = []
    for d in sel:
        p = tmpl.render(messages=[{"role": "user", "content": d["Pregunta"]}],
                        bos_token=tok.bos_token, eos_token=tok.eos_token,
                        add_generation_prompt=True)
        if not p.endswith("<think>\n"):
            raise SystemExit("✗ el prompt no termina en '<think>\\n'")
        prompts.append(p)

    largos = [len(tok(p, add_special_tokens=False).input_ids) for p in prompts]
    mml = max(largos) + args.max_tokens + 64
    print(f">>> prompt max={max(largos)} -> max_model_len={mml}", flush=True)

    llm = LLM(model=args.modelo, tensor_parallel_size=1,
              gpu_memory_utilization=args.gpu_util, max_model_len=mml,
              max_num_seqs=args.max_num_seqs,
              language_model_only=True, trust_remote_code=True)
    outs = llm.generate(prompts, SamplingParams(temperature=0.0,
                                                max_tokens=args.max_tokens))

    import collections
    est = collections.Counter()
    os.makedirs(os.path.dirname(args.salida) or ".", exist_ok=True)
    with open(args.salida, "w") as fh:
        for d, o in zip(sel, outs):
            t = o.outputs[0].text
            if "</think>" not in t:
                # se quedo razonando hasta agotar max_tokens: como target
                # enseñaria a no cerrar el canal
                est["sin_cierre"] += 1
                continue
            cot, _, resp = t.partition("</think>")
            cot, resp = cot.strip(), resp.strip()
            if not resp:
                est["sin_respuesta"] += 1
                continue
            est["ok"] += 1
            fh.write(json.dumps({
                "Pregunta": d["Pregunta"],
                "Razonamiento_Complejo": cot if cot else None,
                "Respuesta": resp,
                "Archivo_fuente": "replay_onpolicy",
            }, ensure_ascii=False) + "\n")
    print(f"\n>>> {est['ok']}/{len(sel)} aceptados")
    for k, v in est.most_common():
        if k != "ok":
            print(f"    descartados por {k}: {v}")
    print(f"✓ {args.salida}")


if __name__ == "__main__":
    main()
