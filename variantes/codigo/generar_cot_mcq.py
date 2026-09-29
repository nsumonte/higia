#!/usr/bin/env python3
"""
generar_cot_mcq.py — genera el razonamiento discriminativo de los MCQ con el
PROPIO modelo base, por rejection sampling.
============================================================================
Dos objetivos de una sola pasada:

1. DISCRIMINACIÓN. El corpus enseña "escribe prosa clínica"; el eval mide
   "descarta cuatro alternativas y elige una". Estos ítems enseñan lo segundo.

2. REPLAY ON-DISTRIBUTION. El CoT lo escribe el propio base, así que por
   construcción está en su distribución. Entrenar con él tira mucho menos del
   modelo que entrenar con texto de otro profesor — que es exactamente el daño
   medido (base 0.8836 -> full 0.7836). No hacen falta los datos de
   preentrenamiento de Qwen, que además no son públicos.

REJECTION SAMPLING, no racionalización
--------------------------------------
El prompt de generación NO revela la respuesta correcta. Se muestrean K
completions y se conservan solo las que llegan a la letra correcta. Si se le
diera la respuesta, el CoT sería una justificación a posteriori: fluida,
convincente y con el razonamiento al revés. El precio es que se pierden los
ítems que el base no sabe resolver — y eso es deseable: no queremos enseñarle
a "razonar" hacia respuestas que no puede derivar.

EL ANDAMIO SE TIRA
------------------
Para generar hace falta pedirle que descarte alternativas y que termine con una
línea `Respuesta: (x)`. Esa instrucción va en el prompt de GENERACIÓN pero NO
se guarda en `Pregunta`: el corpus guarda el enunciado pelado, idéntico al que
el modelo verá en entrenamiento y en evaluación. Si el andamio se colara, el
input de entrenamiento no calzaría con el de eval y estaríamos reintroduciendo
el problema que este corpus viene a resolver.

Que el target termine en `Respuesta: (x)` sí es deliberado: el harness elicita
con `--elicit_suffix "\\n\\nRespuesta: ("`, así que el objetivo de entrenamiento
y la señal de medición quedan alineados. Hoy no lo están: 0 de 118 451
respuestas del corpus terminan en una letra.

PARALELISMO
-----------
Una instancia de vLLM por GPU (`tensor_parallel_size=1`, un 9B entra de sobra en
80 GB) y **todo el shard se le entrega de una vez**: vLLM hace continuous
batching solo. Es lo que separa esto del arnés de eval, que va de una en una.
Con `n=K` los K samples comparten el prefijo en la KV cache, así que muestrear
4 veces cuesta bastante menos que 4×.

Uso (un shard):
  python3 tools/generar_cot_mcq.py --mcq data/mcq_limpio.json \\
      --shard 0/8 --out gen/cot_shard0.jsonl

Normalmente se lanza con tools/gen_cot.sh, que reparte las 8 GPUs.
"""
import argparse
import collections
import json
import os
import re

# El andamio NO lleva instruccion de idioma: no funciona. El base razona en
# ingles y la ignora. Medido dos veces:
#   - eval sobre 500 preguntas con "Razona en español." al final del turno de
#     usuario: 500 de 500 siguieron en ingles, misma accuracy, misma longitud.
#   - generacion: con la instruccion en el andamio, 114 de 128 completions
#     fueron rechazadas por `cot_no_espanol`.
# El idioma se fuerza con APERTURA, prefilleando el canal (ver abajo).
ANDAMIO = (
    "\n\nRazona paso a paso: analiza el caso, evalúa cada alternativa y explica "
    "por qué descartas las incorrectas. Termina con una línea final con el "
    "formato exacto `Respuesta: (letra)`."
)

# PREFILL del canal de razonamiento. El prompt termina en "<think>\n" y se le
# pega esta frase: el modelo continua en el idioma en el que ya esta
# escribiendo, asi que el español queda forzado POR CONSTRUCCION y no por
# obediencia. Medido sobre 200 preguntas: con este prefill, 0 de 200
# razonamientos en ingles (198 de 200 claramente en español); sin el, 200 de
# 200 en ingles.
#
# Se prepende al CoT guardado, no solo al prompt: si no, el target de
# entrenamiento empezaria a media frase.
APERTURA = "Analicemos este caso paso a paso."

RE_FINAL = re.compile(r"respuesta\s*:\s*\(?\s*([a-e])\s*\)?", re.I)

# Filtro de idioma sobre el CoT ACEPTADO: la instruccion no siempre se obedece,
# y un CoT en ingles dentro de un corpus en español es peor que no tenerlo.
RE_ES = re.compile(r"\b(el|la|los|las|de|que|con|por|para|una|este|esta|porque|"
                   r"entonces|paciente|alternativa|descarto|debido)\b", re.I)
RE_EN = re.compile(r"\b(the|of|and|to|is|are|this|that|with|patient|answer|"
                   r"because|therefore|let's|okay|so)\b", re.I)


def es_espanol(texto, margen=1.5):
    """True si el español domina claramente. `margen` evita que un CoT en
    ingles con dos tecnicismos en español cuele."""
    ne, nn = len(RE_ES.findall(texto)), len(RE_EN.findall(texto))
    return ne >= margen * max(1, nn)


def enunciado(item):
    """El enunciado PELADO, idéntico al que construye render_prompts.py."""
    lineas = [item["stem"].strip(), "", "Alternativas:"]
    for l in "abcde":
        if l in item["options"]:
            lineas.append(f"{l}) {item['options'][l]}")
    return "\n".join(lineas)


def letra_final(texto):
    """La letra declarada al final. Se busca la ÚLTIMA aparición: el
    razonamiento menciona letras todo el rato al descartar alternativas."""
    ms = list(RE_FINAL.finditer(texto))
    return ms[-1].group(1).lower() if ms else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modelo", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--n_muestras", type=int, default=4,
                    help="completions por item. Comparten prefijo en la KV cache, "
                         "asi que 4 cuesta bastante menos que 4x1.")
    ap.add_argument("--temperatura", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_tokens", type=int, default=2048,
                    help="techo de generacion. El base razona largo (p50 ~1700 "
                         "tokens en EUNACOM); con 1536 una parte no llegaria a "
                         "cerrar </think> y se rechazaria por truncacion, no por "
                         "estar mal.")
    ap.add_argument("--max_model_len", type=int, default=0,
                    help="0 = se calcula como max(prompt) + max_tokens + margen")
    ap.add_argument("--max_num_seqs", type=int, default=256,
                    help="secuencias EN VUELO a la vez en la GPU. Este es el "
                         "paralelismo real: vLLM las planifica con continuous "
                         "batching. Subirlo pide mas KV cache; si no cabe, vLLM "
                         "lo recorta solo.")
    ap.add_argument("--gpu_util", type=float, default=0.85)
    ap.add_argument("--sin_filtro_idioma", action="store_true",
                    help="acepta CoT en cualquier idioma (no recomendado)")
    ap.add_argument("--seleccion", choices=["corta", "mediana", "azar", "todas"],
                    default="mediana",
                    help="[SELECCION] cual de las trazas ACERTADAS se conserva. "
                         "'corta' era el comportamiento anterior y fue un ERROR: "
                         "se justifico como control de divagacion, pero construye "
                         "el aplanamiento del razonamiento DENTRO del corpus. "
                         "Medido: el CoT de v5/v7 promedia 701 palabras contra las "
                         "1414 que el base produce libremente, y v7 acabo razonando "
                         "la mitad que el base (think p50 1509 vs 2634). El "
                         "experimento A midio que recortar el razonamiento cuesta "
                         "4.8 puntos y B2 que no se recupera en inferencia. "
                         "'mediana' conserva la distribucion natural sin quedarse "
                         "con la cola larga, que si tiende a divagar. "
                         "'todas' guarda cada traza acertada como ejemplo separado: "
                         "es lo que hace STaR/RFT y el mecanismo por el que un "
                         "modelo SUPERA a su propio muestreo, a costa de "
                         "multiplicar el tamaño del corpus.")
    ap.add_argument("--limite", type=int, default=0, help="solo los primeros N (humo)")
    args = ap.parse_args()

    si, sn = (int(x) for x in args.shard.split("/"))
    items = json.load(open(args.mcq))
    if args.limite:
        items = items[:args.limite]
    if sn > 1:
        items = [q for i, q in enumerate(items) if i % sn == si]
    print(f">>> shard {si}/{sn}: {len(items)} items", flush=True)

    from transformers import AutoTokenizer
    from jinja2 import Template
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.modelo, token=os.environ.get("HF_TOKEN"))
    if not tok.chat_template:
        raise SystemExit("✗ el tokenizer no trae chat_template")
    tmpl = Template(tok.chat_template)

    # El prompt de generacion = enunciado + andamio, renderizado con la MISMA
    # plantilla y add_generation_prompt=True, que en native deja "<think>\n"
    # abierto. El andamio no se guarda.
    prompts = []
    for q in items:
        uc = enunciado(q) + ANDAMIO
        p = tmpl.render(
            messages=[{"role": "user", "content": uc}],
            bos_token=tok.bos_token, eos_token=tok.eos_token,
            add_generation_prompt=True)
        if not p.endswith("<think>\n"):
            raise SystemExit(f"✗ el prompt no termina en '<think>\\n' sino en "
                             f"{p[-20:]!r}; el prefill de idioma no se puede "
                             "pegar de forma fiable.")
        prompts.append(p + APERTURA)
    print(f">>> ejemplo de prompt (cola): {prompts[0][-90:]!r}", flush=True)

    largos = [len(tok(p, add_special_tokens=False).input_ids) for p in prompts]
    mml = args.max_model_len or (max(largos) + args.max_tokens + 64)
    print(f">>> prompts: max={max(largos)} tok  p50={sorted(largos)[len(largos)//2]} "
          f"-> max_model_len={mml}", flush=True)

    llm = LLM(model=args.modelo, tensor_parallel_size=1,
              gpu_memory_utilization=args.gpu_util,
              max_model_len=mml, max_num_seqs=args.max_num_seqs,
              language_model_only=True, trust_remote_code=True)
    sp = SamplingParams(n=args.n_muestras, temperature=args.temperatura,
                        top_p=args.top_p, max_tokens=args.max_tokens)

    print(f">>> generando {len(prompts)} prompts x {args.n_muestras} muestras, "
          f"hasta {args.max_num_seqs} secuencias en vuelo (continuous batching)",
          flush=True)
    salidas = llm.generate(prompts, sp)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rech = collections.Counter()
    n_ok = 0
    largos_cot = []
    with open(args.out, "w") as fh:
        for q, out in zip(items, salidas):
            correcta = q["correct"]
            validas = []
            for cand in out.outputs:
                txt = cand.text
                # el prompt deja <think> abierto: el modelo cierra con </think>
                if "</think>" not in txt:
                    # se quedo razonando hasta agotar max_tokens. Inservible como
                    # target: el target de entrenamiento TIENE que cerrar el canal.
                    rech["sin_cierre_think"] += 1
                    continue
                cot, _, resp = txt.partition("</think>")
                # el prefill vive en el PROMPT, asi que la generacion empieza a
                # media frase. Se le devuelve delante para que el target de
                # entrenamiento sea un razonamiento completo.
                cot = (APERTURA + cot).strip()
                resp = resp.strip()
                if not cot:
                    rech["cot_vacio"] += 1
                    continue
                l = letra_final(resp)
                if l is None:
                    rech["sin_linea_respuesta"] += 1
                    continue
                if l != correcta:
                    rech["letra_incorrecta"] += 1
                    continue
                if not args.sin_filtro_idioma and not es_espanol(cot):
                    rech["cot_no_espanol"] += 1
                    continue
                validas.append((cot, resp))
            if not validas:
                rech["item_sin_ninguna_valida"] += 1
                continue
            # [SELECCION] Ver la ayuda de --seleccion. Quedarse con la MAS CORTA
            # era el comportamiento anterior y fue un error: aplana el
            # razonamiento dentro del propio corpus.
            validas.sort(key=lambda x: len(x[0]))
            if args.seleccion == "corta":
                elegidas = [validas[0]]
            elif args.seleccion == "mediana":
                elegidas = [validas[len(validas) // 2]]
            elif args.seleccion == "azar":
                import random as _r
                elegidas = [_r.Random(abs(hash(q["id"])) % (2 ** 31)).choice(validas)]
            else:
                elegidas = validas
            for _j, (cot, resp) in enumerate(elegidas):
                n_ok += 1
                largos_cot.append(len(cot.split()))
                fh.write(json.dumps({
                    "id": q["id"] if len(elegidas) == 1 else f"{q['id']}_t{_j}",
                    "fuente": q["fuente"],
                    "Pregunta": enunciado(q),      # PELADO, sin el andamio
                    "Razonamiento_Complejo": cot,
                    "Respuesta": resp,
                    "correct": correcta,
                    "Archivo_fuente": f"mcq_{q['fuente']}",
                    "meta": {**(q.get("meta") or {}), "seleccion": args.seleccion,
                             "n_validas": len(validas)},
                }, ensure_ascii=False) + "\n")

    print(f"\n=== shard {si}/{sn} ===")
    print(f"  aceptados: {n_ok}/{len(items)}  ({n_ok/max(1,len(items)):.1%})")
    print(f"  rechazos (por completion, de {len(items)*args.n_muestras} muestras):")
    for k, v in rech.most_common():
        print(f"    {k:28s} {v:7d}")
    if largos_cot:
        L = sorted(largos_cot)
        q = lambda p: L[min(len(L) - 1, int(p * len(L)))]
        print(f"  CoT aceptado (palabras): media={sum(L)/len(L):.0f} "
              f"p10={q(.1)} p50={q(.5)} p90={q(.9)} max={L[-1]}  "
              f"IQR/med={(q(.75)-q(.25))/max(1,q(.5)):.2f}")
        print("    (v4 tiene IQR/med=0.30, casi longitud fija: esa falta de "
              "varianza es lo que se busca corregir)")
    print(f"  -> {args.out}")


if __name__ == "__main__":
    main()
