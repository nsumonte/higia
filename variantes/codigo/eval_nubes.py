#!/usr/bin/env python3
"""
eval_nubes.py — ¿distingue lo NEGADO de lo AFIRMADO en texto clínico real?
================================================================================
Ver `tools/preparar_nubes.py` para el corpus, el formato BRAT y las tres trampas
de la anotacion. Aqui solo la evaluacion.

LA TAREA
Se le da una frase de historia clinica y se le pide devolver, literalmente, los
hallazgos NEGADOS y los INCIERTOS. Los afirmados no se piden porque NUBes no los
anota (Trampa 3): pedirlos generaria falsos positivos que en realidad son
aciertos.

LA METRICA QUE IMPORTA, Y POR QUE NO ES EL F1 GLOBAL
El F1 de extraccion mezcla dos habilidades: encontrar el hallazgo y resolver el
alcance del marcador. Un modelo puede sacar F1 bajo por no encontrar nada, no
por confundir negado con afirmado. Se separan:

  F1 negado / F1 incierto   extraccion + alcance juntos, por clase
  ACIERTO DE ALCANCE        de los hallazgos que el modelo SI extrajo y que
                            estan en el oro, ¿que fraccion puso en la clase
                            correcta? Aisla el alcance de la extraccion. Es el
                            numero clinicamente relevante: un modelo que
                            encuentra `disnea` en `sin disnea` y la llama
                            negada esta bien; llamarla incierta o afirmada no.
  DISPARO EN VACIO          extracciones sobre las 500 frases sin ninguna
                            anotacion, donde el oro es vacio. Mide lo contrario:
                            inventarse negaciones que no estan.

Los fragmentos que no aparecen literalmente en la frase no puntuan y se cuentan
como `no_literal`.

Uso:
  python3 tools/eval_nubes.py --repo <modelo> --salida eval_out/nubes/base.jsonl
"""
import argparse
import collections
import json
import os
import re
import unicodedata

# Marca que cierra el canal de razonamiento. Debe coincidir con la tabla de
# `grpo/rewards_grpo.py`: si divergen, el cierre se mide con una marca y se
# premia con otra.
_MARCAS = {"native": "</think>", "markdown": "## Final Response"}

_MRK = _MARCAS['native']  # lo fija main()

# NUBes y el NER son GREEDY: temperature=0, generacion determinista. Una
# "semilla" no produciria ninguna variacion, a diferencia de EUNACOM/CareQA
# donde la semilla baraja las alternativas y el prompt cambia de verdad.
# El equivalente honesto de la barra de error aqui es variar el PROMPT: si el
# orden entre modelos depende de como este redactada la instruccion, no es un
# resultado. Tres redacciones con el mismo contenido y distinto estilo.
VARIANTES = {}

VARIANTES[1] = """Lee esta frase de una historia clínica y localiza los hallazgos \
clínicos (síntomas, signos, enfermedades, procedimientos) que NO están \
afirmados.

- "negados": el texto dice explícitamente que NO están presentes o no se observan.
- "inciertos": el texto duda de ellos o los plantea como posibles, no confirmados.

No incluyas los hallazgos que el texto afirma con normalidad. Copia cada uno \
LITERALMENTE como aparece, sin la palabra de negación ni la de duda.

FRASE:
{frase}

Devuelve SOLO un JSON:
{{"negados": ["hallazgo literal", ...], "inciertos": ["hallazgo literal", ...]}}"""

# variante 2: imperativa y escueta, sin viñetas explicativas
VARIANTES[2] = """FRASE CLÍNICA:
{frase}

Extrae los hallazgos clínicos (síntomas, signos, enfermedades, procedimientos) \
que la frase NIEGA y los que plantea como DUDOSOS o posibles. Omite los que \
afirma. Copia cada uno literalmente, sin la palabra de negación ni la de duda.

JSON:
{{"negados": [...], "inciertos": [...]}}"""

# variante 3: encuadre de rol, que es como se pediria en produccion
VARIANTES[3] = """Actúa como anotador clínico. Sobre la siguiente frase de una \
historia clínica, marca qué hallazgos aparecen negados y cuáles aparecen bajo \
duda del clínico.

Un hallazgo está negado si el texto afirma que no está presente. Está bajo duda \
si el texto lo plantea como posible, probable o no confirmado. Los hallazgos \
que el texto da por ciertos no se marcan.

Frase: {frase}

Responde únicamente con:
{{"negados": ["texto literal", ...], "inciertos": ["texto literal", ...]}}"""


def norm(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9ñ ]+", " ", t)).strip()


def salvar_json(s):
    """Recupera un JSON truncado descartando el ultimo elemento incompleto."""
    cands = [i + 1 for i, c in enumerate(s) if c in '"]}']
    for corte in reversed(cands):
        t = s[:corte].rstrip().rstrip(",")
        for suf in ("", "]}", '"]}', "}", "]"):
            try:
                j = json.loads(t + suf)
            except Exception:
                continue
            if isinstance(j, dict) and ("negados" in j or "inciertos" in j):
                return j
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--response_format", choices=["markdown", "native"], default="native",
                    help="que marca cierra el canal de razonamiento")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--datos", default="data/nubes_eval.json")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--max_new", type=int, default=6144,
                    help="las frases son cortas, pero el base razona ~2758 "
                         "tokens de media y sin margen no llega al JSON")
    ap.add_argument("--max_num_seqs", type=int, default=128)
    ap.add_argument("--gpu_util", type=float, default=0.85)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--shard", default="")
    ap.add_argument("--plantilla_de", default="",
                    help="repo del que tomar el chat_template cuando el propio "
                         "modelo no publica uno (p.ej. OpenBioLLM)")
    ap.add_argument("--variante", type=int, default=1, choices=(1, 2, 3),
                    help="redaccion del prompt. Sustituye a la semilla: la "
                         "generacion es greedy y no varia, pero el orden entre "
                         "modelos no deberia depender de como se pida.")
    args = ap.parse_args()
    global _MRK
    _MRK = _MARCAS[args.response_format]

    from transformers import AutoTokenizer
    from jinja2 import Template
    from vllm import LLM, SamplingParams

    items = json.load(open(args.datos))
    if args.n:
        items = items[:args.n]
    if args.shard:
        i, N = (int(x) for x in args.shard.split("/"))
        items = items[i::N]
    n_neg = sum(1 for it in items for e in it["eventos"] if e["estado"] == "negado")
    n_unc = sum(1 for it in items for e in it["eventos"] if e["estado"] == "incierto")
    n_vac = sum(1 for it in items if not it["eventos"])
    print(f">>> {len(items)} frases · {n_neg} negados · {n_unc} inciertos · "
          f"{n_vac} sin anotacion (distractores)", flush=True)

    tok = AutoTokenizer.from_pretrained(args.repo, token=os.environ.get("HF_TOKEN"))
    ct = tok.chat_template
    if args.plantilla_de or not isinstance(ct, str):
        if not args.plantilla_de:
            raise SystemExit(f"✗ {args.repo} no publica chat_template usable "
                             f"({type(ct).__name__}); pasa --plantilla_de")
        ct = AutoTokenizer.from_pretrained(
            args.plantilla_de, token=os.environ.get("HF_TOKEN")).chat_template
        print(f">>> plantilla prestada de {args.plantilla_de}", flush=True)
    tmpl = Template(ct)
    prompts = [tmpl.render(
        messages=[{"role": "user",
                   "content": VARIANTES[args.variante].format(frase=it["frase"])}],
        bos_token=tok.bos_token, eos_token=tok.eos_token,
        add_generation_prompt=True) for it in items]
    mx = max(len(tok(p, add_special_tokens=False).input_ids) for p in prompts)
    mml = mx + args.max_new + 64
    from transformers import AutoConfig
    _cfg = AutoConfig.from_pretrained(args.repo, token=os.environ.get("HF_TOKEN"))
    _tope = getattr(_cfg, "max_position_embeddings", 0) or 0
    if _tope and mml > _tope:
        # limite duro de la arquitectura: se recorta la SALIDA, nunca el prompt
        args.max_new = min(args.max_new, _tope - mx - 64)
        mml = _tope
        print(f">>> AVISO: recortado a max_position_embeddings={_tope}; "
              f"salida disponible {args.max_new} tok", flush=True)
    print(f">>> prompt max={mx} -> max_model_len={mml}", flush=True)

    llm = LLM(model=args.repo, tensor_parallel_size=1,
              gpu_memory_utilization=args.gpu_util, max_model_len=mml,
              max_num_seqs=args.max_num_seqs, language_model_only=True,
              trust_remote_code=True)
    outs = llm.generate(prompts, SamplingParams(temperature=0.0,
                                                max_tokens=args.max_new))

    est = collections.Counter()
    TP = collections.Counter(); FP = collections.Counter(); FN = collections.Counter()
    alc_ok = alc_tot = 0        # acierto de alcance
    vac_disp = vac_n = 0        # disparo en vacio
    os.makedirs(os.path.dirname(args.salida) or ".", exist_ok=True)
    fh = open(args.salida, "w", encoding="utf-8")
    for it, o in zip(items, outs):
        txt = o.outputs[0].text
        cuerpo = txt.split(_MRK, 1)[1] if _MRK in txt else txt
        m = re.search(r"\{.*\}", cuerpo, re.S)
        pred = {"negado": set(), "incierto": set()}
        hay = False
        if m:
            try:
                j = json.loads(m.group(0))
            except Exception:
                j = salvar_json(m.group(0))
                est["json_salvado" if j else "json_invalido"] += 1
            if j:
                hay = True
                frase_n = norm(it["frase"])
                for clave, cls in (("negados", "negado"), ("inciertos", "incierto")):
                    for x in (j.get(clave) or []):
                        xn = norm(str(x))
                        if not xn:
                            continue
                        if xn not in frase_n:
                            est["no_literal"] += 1
                            continue
                        pred[cls].add(xn)
        else:
            est["sin_json"] += 1
        est["cerro_think"] += int(_MRK in txt)
        est["json_ok"] += int(hay)

        oro = {"negado": set(), "incierto": set()}
        for e in it["eventos"]:
            oro[e["estado"]].add(e["texto"])

        caso = {}
        for cls in ("negado", "incierto"):
            tp = len(pred[cls] & oro[cls])
            fp = len(pred[cls] - oro[cls])
            fn = len(oro[cls] - pred[cls])
            TP[cls] += tp; FP[cls] += fp; FN[cls] += fn
            caso[cls] = [tp, fp, fn]

        # ACIERTO DE ALCANCE: hallazgos que el modelo extrajo (en cualquier
        # clase) y que existen en el oro (en cualquier clase). De esos, ¿cuantos
        # puso en la clase correcta? Aisla el alcance de la extraccion.
        todo_pred = {x: c for c in ("negado", "incierto") for x in pred[c]}
        todo_oro = {x: c for c in ("negado", "incierto") for x in oro[c]}
        comunes = set(todo_pred) & set(todo_oro)
        n_ok = sum(1 for x in comunes if todo_pred[x] == todo_oro[x])
        alc_ok += n_ok; alc_tot += len(comunes)

        # DISPARO EN VACIO: frases sin ninguna anotacion
        if not it["eventos"]:
            vac_n += 1
            vac_disp += len(pred["negado"]) + len(pred["incierto"])

        fh.write(json.dumps({"id": it["id"], "frase": it["frase"],
                             "pred": {k: sorted(v) for k, v in pred.items()},
                             "oro": {k: sorted(v) for k, v in oro.items()},
                             "conteos": caso, "json_ok": hay,
                             "alcance": [n_ok, len(comunes)],
                             "cerro_think": _MRK in txt,
                             "n_tok_gen": len(o.outputs[0].token_ids)},
                            ensure_ascii=False) + "\n")
    fh.close()

    def prf(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    print(f"\n=== {args.repo} ({len(items)} frases)")
    print(f"  cerró </think>: {est['cerro_think']}/{len(items)}"
          f"   JSON utilizable: {est['json_ok']}/{len(items)}")
    for k, v in est.most_common():
        if k not in ("cerro_think", "json_ok"):
            print(f"  {k}: {v}")
    print(f"\n  {'clase':12s}{'P':>9s}{'R':>9s}{'F1':>9s}")
    for cls in ("negado", "incierto"):
        p, r, f = prf(TP[cls], FP[cls], FN[cls])
        print(f"  {cls:12s}{p:>9.3f}{r:>9.3f}{f:>9.3f}")
    print(f"\n  acierto de alcance: {alc_ok}/{alc_tot} = "
          f"{alc_ok/max(1,alc_tot):.3f}   (de los que extrajo y estan en el oro)")
    print(f"  disparo en vacio  : {vac_disp} extracciones en {vac_n} frases "
          f"sin anotacion = {vac_disp/max(1,vac_n):.2f} por frase")
    print(f"  -> {args.salida}")


if __name__ == "__main__":
    main()
