#!/usr/bin/env python3
"""
eval_argmining.py — CasiMedicos-Arg: ¿estructura el razonamiento como un médico?
================================================================================
QUE MIDE, Y POR QUE ES DISTINTO DE TODO LO ANTERIOR
Hasta ahora solo medimos si el modelo acierta la letra. Esto mide si la
EXPLICACION tiene la estructura argumentativa que un medico anota: que trozos
son PREMISA (los datos del caso, los hallazgos) y cuales son CLAIM (las
afirmaciones que sostienen o descartan una alternativa).

    622 casos · es/en/fr/it · BIO sobre Claim y Premise
    I-Claim 52655 · I-Premise 36362 · O 18099 · B-Claim 4959 · B-Premise 2264
    69 de 622 filas sin anotar -> se excluyen

AVISO DE CONTAMINACION, IMPRESCINDIBLE AL REPORTAR
Los 622 casos son EXACTAMENTE los de `casimedicos-exp` que entraron en el
corpus de entrenamiento de v5/v7/v9 (verificado: 622/622). Los modelos SFT han
visto estos textos.

Lo que NO han visto son las etiquetas argumentativas: la tarea es otra. Aun asi
el solape de texto favorece a los SFT frente al base, y hay que decirlo. El
numero es interpretable como "dada una explicacion que quizas memorizo, ¿sabe
descomponerla?", no como generalizacion a casos nuevos.

COMO SE EVALUA
Generacion, no clasificacion: no podemos poner una cabeza de etiquetado sobre un
modelo que solo sabe generar. Se le pide que copie los fragmentos que son
premisa y los que son claim, y se alinean sus fragmentos con los spans de oro.

  - Metrica laxa (principal): F1 a nivel de TOKEN por clase. Un fragmento que
    solapa parcialmente con el oro puntua en proporcion. Es lo justo para
    generacion libre, donde exigir limites exactos penalizaria diferencias de
    puntuacion o de una palabra.
  - Metrica estricta: F1 de span exacto, para referencia. Sera muy baja en
    todos los modelos y no deberia usarse para comparar.

Los fragmentos que el modelo devuelve y NO aparecen literalmente en el texto se
cuentan como `no_literal` y no puntuan: son alucinacion, y contarlos como acierto
parcial premiaria inventar.

Uso:
  python3 tools/eval_argmining.py --repo <modelo> --salida <out.jsonl>
"""
import argparse
import ast
import collections
import json
import os
import re
import unicodedata

PROMPT = """A continuación tienes un caso clínico con su explicación razonada.

Identifica en el texto:
- PREMISAS: los datos objetivos del caso (síntomas, hallazgos, resultados de exámenes, antecedentes).
- AFIRMACIONES: los juicios del autor que sostienen o descartan una alternativa (diagnósticos, conclusiones, valoraciones).

Copia los fragmentos LITERALMENTE del texto, sin reformular.

TEXTO:
{texto}

Devuelve SOLO un JSON:
{{"premisas": ["fragmento literal", ...], "afirmaciones": ["fragmento literal", ...]}}"""


def norm(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9ñ ]+", " ", t)).strip()


def spans_de_bio(toks, labs):
    """[(tipo, i_ini, i_fin)] a partir del etiquetado BIO."""
    out, cur = [], None
    for i, (t, l) in enumerate(zip(toks, labs)):
        if l.startswith("B-"):
            if cur:
                out.append(cur)
            cur = [l[2:], i, i + 1]
        elif l.startswith("I-") and cur and cur[0] == l[2:]:
            cur[2] = i + 1
        else:
            if cur:
                out.append(cur)
            cur = None
    if cur:
        out.append(cur)
    return [tuple(x) for x in out]


def localizar(frag, toks_norm):
    """Indices de tokens que cubre `frag` si aparece literalmente. () si no."""
    f = norm(frag).split()
    if not f:
        return ()
    n = len(f)
    for i in range(len(toks_norm) - n + 1):
        if toks_norm[i:i + n] == f:
            return tuple(range(i, i + n))
    return ()


def salvar_json(s):
    """Recupera un JSON truncado a media lista descartando el ultimo elemento
    incompleto. Sin esto un caso que cerro </think> y emitio 8 fragmentos
    validos antes de agotar el presupuesto puntua cero. Se cuenta aparte como
    `json_salvado` para que se vea cuanto pesa el rescate."""
    cands = [i + 1 for i, c in enumerate(s) if c in '"]}']
    for corte in reversed(cands):
        t = s[:corte].rstrip().rstrip(",")
        for suf in ("", "]}", '"]}', "}", "]"):
            try:
                j = json.loads(t + suf)
            except Exception:
                continue
            if isinstance(j, dict) and ("premisas" in j or "afirmaciones" in j):
                return j
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--idioma", default="es")
    ap.add_argument("--split", default="todos",
                    help="`todos` = train+validation+test (553 casos anotados). "
                         "El split de HiTZ existe para ENTRENAR un etiquetador "
                         "BIO supervisado; aqui se evalua zero-shot y ningun "
                         "modelo ha visto las etiquetas, asi que ningun split "
                         "es mas limpio que otro (los 622 textos estan "
                         "contaminados por igual). Quedarse solo en test "
                         "descarta el 79% de los datos sin ganar nada. Se "
                         "guarda el split por caso para poder reportar los 117 "
                         "de test aparte.")
    ap.add_argument("--max_new", type=int, default=16384,
                    help="EL BASE NO CIERRA EL CANAL. Con 2048 fue 12/12 "
                         "sin_json; con 6144, 8/12 seguian sin cerrar </think> "
                         "(bucles del tipo \"Wait, I need to check if X is "
                         "spelled correctly. Yes. Okay.\"). Es la misma "
                         "patologia que da 0.780 de respuestas terminadas en "
                         "EUNACOM. Se le da presupuesto de sobra para que el F1 "
                         "no acabe midiendo quien termina en vez de quien "
                         "estructura bien.")
    ap.add_argument("--max_num_seqs", type=int, default=64)
    ap.add_argument("--gpu_util", type=float, default=0.85)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--shard", default="",
                    help="`i/N`: reparte los casos entre N GPUs. El reparto es "
                         "intercalado (items[i::N]), no por bloques, para que "
                         "los casos largos no se acumulen en un shard y ese "
                         "marque el reloj de todos.")
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer
    from jinja2 import Template
    from vllm import LLM, SamplingParams

    dd = load_dataset("HiTZ/casimedicos-arg", args.idioma)
    splits = list(dd) if args.split == "todos" else [args.split]
    P = lambda x: ast.literal_eval(x) if isinstance(x, str) and x.strip() else None
    items = []
    for sp in splits:
        for r in dd[sp]:
            L, T = P(r["labels"]), P(r["text"])
            if not L or not T:
                continue
            toks = [t for ln in T for t in ln]
            labs = [l for ln in L for l in ln]
            if len(toks) != len(labs):
                continue
            items.append({"id": r["id"], "split": sp, "toks": toks,
                          "oro": spans_de_bio(toks, labs)})
    if args.n:
        items = items[:args.n]
    if args.shard:
        i, N = (int(x) for x in args.shard.split("/"))
        items = items[i::N]
    print(f">>> {len(items)} casos anotados ({args.idioma}/{'+'.join(splits)})",
          flush=True)

    tok = AutoTokenizer.from_pretrained(args.repo, token=os.environ.get("HF_TOKEN"))
    tmpl = Template(tok.chat_template)
    prompts = []
    for it in items:
        p = tmpl.render(messages=[{"role": "user",
                                   "content": PROMPT.format(texto=" ".join(it["toks"]))}],
                        bos_token=tok.bos_token, eos_token=tok.eos_token,
                        add_generation_prompt=True)
        prompts.append(p)
    largos = [len(tok(p, add_special_tokens=False).input_ids) for p in prompts]
    mml = max(largos) + args.max_new + 64
    print(f">>> prompt max={max(largos)} -> max_model_len={mml}", flush=True)

    llm = LLM(model=args.repo, tensor_parallel_size=1, gpu_memory_utilization=args.gpu_util,
              max_model_len=mml, max_num_seqs=args.max_num_seqs,
              language_model_only=True, trust_remote_code=True)
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=args.max_new))

    TP = collections.Counter(); FP = collections.Counter(); FN = collections.Counter()
    exactos = collections.Counter(); n_oro = collections.Counter()
    est = collections.Counter()
    os.makedirs(os.path.dirname(args.salida) or ".", exist_ok=True)
    fh = open(args.salida, "w", encoding="utf-8")
    for it, o in zip(items, outs):
        txt = o.outputs[0].text
        cuerpo = txt.split("</think>", 1)[1] if "</think>" in txt else txt
        m = re.search(r"\{.*\}", cuerpo, re.S)
        pred = {"premisas": [], "afirmaciones": []}
        hay_json = False
        if m:
            try:
                j = json.loads(m.group(0))
            except Exception:
                j = salvar_json(m.group(0))
                est["json_salvado" if j else "json_invalido"] += 1
            if j:
                hay_json = True
                pred = {"premisas": list(j.get("premisas") or []),
                        "afirmaciones": list(j.get("afirmaciones") or [])}
        else:
            est["sin_json"] += 1
        est["cerro_think"] += int("</think>" in txt)
        est["json_ok"] += int(hay_json)

        toks_norm = norm(" ".join(it["toks"])).split()
        # el oro se reindexa sobre la version normalizada, que puede diferir en
        # longitud; se recalcula por texto para que ambos lados sean comparables
        pred_tok = {"Premise": set(), "Claim": set()}
        for clave, tipo in (("premisas", "Premise"), ("afirmaciones", "Claim")):
            for frag in pred[clave]:
                idx = localizar(frag, toks_norm)
                if not idx:
                    est["frag_no_literal"] += 1
                    continue
                pred_tok[tipo] |= set(idx)
        oro_tok = {"Premise": set(), "Claim": set()}
        oro_spans = collections.defaultdict(list)
        for tipo, a, b in it["oro"]:
            frag = " ".join(it["toks"][a:b])
            idx = localizar(frag, toks_norm)
            if idx:
                oro_tok[tipo] |= set(idx)
                oro_spans[tipo].append(norm(frag))
            n_oro[tipo] += 1
        caso = {}
        for tipo in ("Premise", "Claim"):
            tp = len(pred_tok[tipo] & oro_tok[tipo])
            fp = len(pred_tok[tipo] - oro_tok[tipo])
            fn = len(oro_tok[tipo] - pred_tok[tipo])
            TP[tipo] += tp; FP[tipo] += fp; FN[tipo] += fn
            caso[tipo] = [tp, fp, fn]
        # estricto: fragmento devuelto identico a un span de oro
        for clave, tipo in (("premisas", "Premise"), ("afirmaciones", "Claim")):
            for frag in pred[clave]:
                if norm(frag) in oro_spans[tipo]:
                    exactos[tipo] += 1
        # los conteos por caso permiten recalcular el F1 sobre cualquier
        # subconjunto sin volver a generar: en particular la interseccion de
        # casos que TODOS los modelos contestaron, que es la comparacion
        # limpia de estructura argumentativa
        fh.write(json.dumps({"id": it["id"], "split": it["split"],
                             "pred": pred, "conteos": caso,
                             "n_oro": {k: len(v) for k, v in oro_spans.items()},
                             "cerro_think": "</think>" in txt, "json_ok": hay_json,
                             "n_tok_gen": len(o.outputs[0].token_ids),
                             "raw": txt[-1200:]},
                            ensure_ascii=False) + "\n")
    fh.close()

    print(f"\n=== {args.repo}   ({len(items)} casos)")
    print(f"  cerro </think>: {est['cerro_think']}/{len(items)}"
          f"   JSON utilizable: {est['json_ok']}/{len(items)}")
    for k, v in est.most_common():
        if k not in ("cerro_think", "json_ok"):
            print(f"  {k}: {v}")
    f1s = []
    print(f"\n  {'clase':10s}{'P':>8s}{'R':>8s}{'F1':>8s}   (a nivel de token)")
    for tipo in ("Premise", "Claim"):
        p = TP[tipo] / (TP[tipo] + FP[tipo]) if TP[tipo] + FP[tipo] else 0.0
        r = TP[tipo] / (TP[tipo] + FN[tipo]) if TP[tipo] + FN[tipo] else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        f1s.append(f)
        print(f"  {tipo:10s}{p:8.3f}{r:8.3f}{f:8.3f}")
    print(f"  {'F1-macro':10s}{'':8s}{'':8s}{sum(f1s)/len(f1s):8.3f}")
    print(f"\n  spans exactos: " + "  ".join(
        f"{t}={exactos[t]}/{n_oro[t]}" for t in ("Premise", "Claim")))
    print(f"  -> {args.salida}")


if __name__ == "__main__":
    main()
