#!/usr/bin/env python3
"""
construir_corpus_v7.py — ensambla el corpus v7 desde sus seis fuentes.
======================================================================
    v4              118 451   conocimiento previo (64% con CoT)
    MCQ v5           12 044   HEAD-QA + CasiMedicos, CoT del propio base
    PubMed v6        46 161   refuerzo de conocimiento, SIN razonamiento
    MCQ v6            2 278   los MCQ de PubMed, rebarajados, CoT del base
    MCQ teacher         ~320  los que el base NO resolvio, de un teacher externo
                              (no son on-distribution: marcados aparte para
                              poder ablacionarlos)
    MCQ noto            ~1600 "Ninguna de las anteriores", mitad positivos y
                              mitad negativos. El SFT EMPEORA esa condicion
                              (penalizacion 28.3 -> 39.7 puntos), y sin los
                              negativos se enseñaria "si ves NOTA, eligela"

TRATAMIENTO POR TIPO
Los registros sin `Razonamiento_Complejo` (v4-sin-CoT y los 46 k de PubMed)
llevan el canal `<think>` vacio, y el trainer parcheado lo ENMASCARA en la loss
(`patch_mask_think.py`): inyectan hechos sin decirle al modelo si debe pensar.
Los MCQ llevan CoT y la loss cae sobre think + respuesta. Ese reparto lo decide
el trainer a partir de la presencia del campo, asi que aqui basta con no
inventarse un CoT donde no lo hay.

`taxonomia_bloom` se deja AUSENTE en todo: v4 tampoco la tiene, el curriculum de
Bloom esta inerte, y etiquetar solo una parte los agruparia al principio de cada
epoca.

LO QUE SE VERIFICA
  - contrato del trainer: Pregunta y Respuesta no vacias (las filas sin ellas
    las descarta EN SILENCIO, asi que hay que atraparlas aqui);
  - duplicados por enunciado normalizado, ENTRE fuentes y dentro de cada una;
  - los MCQ terminan en `Respuesta: (letra)`, que es lo que alinea el target con
    el `--elicit_suffix` del arnes;
  - ningun `<think>`/`</think>` suelto dentro de los campos: el trainer los
    inserta, y uno extra rompe la estructura del canal;
  - limite de tokens con la PLANTILLA REAL. Los que se pasan se excluyen: el
    trainer los truncaria conservando la cola, o sea cortando el razonamiento
    por la mitad.

Uso:
  python3 tools/construir_corpus_v7.py --dry_run
  python3 tools/construir_corpus_v7.py --salida /home/nvidia/higia/shared/data/corpus_v7.json
"""
import argparse
import collections
import json
import os
import re
import unicodedata

RE_LINEA = re.compile(r'respuesta\s*:\s*\(?\s*([a-e])\s*\)?', re.I)


def norm(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9ñ ]+', ' ', t)).strip()


def de_v6_mensajes(r):
    u = a = None
    for m in r.get("messages", []):
        if m["role"] == "user":
            u = str(m["content"])
        elif m["role"] == "assistant":
            a = str(m["content"])
    return u, a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4", default="/home/nvidia/higia/shared/data/corpus_v4_limpio.json")
    ap.add_argument("--mcq_v5", default="gen/cot_mcq_4096.jsonl")
    ap.add_argument("--v6", default="/home/nvidia/corpus_v6_mas_refuerzo.json")
    ap.add_argument("--mcq_v6", default="gen/cot_v6_4096.jsonl")
    ap.add_argument("--mcq_v6_teacher", default="gen/cot_v6_teacher.jsonl",
                    help="los que el base no resolvio, destilados de un teacher")
    ap.add_argument("--mcq_noto", default="gen/cot_noto.jsonl",
                    help="items con 'Ninguna de las anteriores' (positivos y "
                         "negativos): el SFT empeora esa condicion y hay que "
                         "enseñarla explicitamente")
    ap.add_argument("--salida", default="/home/nvidia/higia/shared/data/corpus_v7.json")
    ap.add_argument("--limite", type=int, default=4096)
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--sin_pubmed", action="store_true",
                    help="excluye los 46k registros de PubMed. `eval_incorpus` "
                         "(5394 MCQ sobre esos mismos abstracts, 0 solape de "
                         "enunciados) mostro que NO se aprendieron: v7 quedo por "
                         "debajo del base justo donde habia visto el material "
                         "(0.8493 vs 0.8581, p=0.019) y el deficit era MAYOR en "
                         "los abstracts vistos que en los no vistos.")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from jinja2 import Template
    tok = AutoTokenizer.from_pretrained(args.model_path,
                                        token=os.environ.get("HF_TOKEN"))
    tmpl = Template(tok.chat_template)
    SYS = "Eres un asistente médico experto. Responde de forma precisa y razonada."

    def render_tok(preg, cot, resp):
        a = (f"<think>\n{cot}\n</think>\n\n{resp}" if cot
             else f"<think>\n\n</think>\n\n{resp}")
        full = tmpl.render(messages=[{"role": "user", "content": preg},
                                     {"role": "assistant", "content": a}],
                           bos_token=tok.bos_token, eos_token=tok.eos_token,
                           system_message=SYS, add_generation_prompt=False)
        return len(tok(full, add_special_tokens=False).input_ids)

    # sobrecoste fijo de la plantilla, para no renderizar 180k veces
    OV = render_tok("x", "", "y") - len(tok("x", add_special_tokens=False).input_ids) \
        - len(tok("y", add_special_tokens=False).input_ids)
    print(f">>> sobrecoste de la plantilla: {OV} tokens\n")

    bruto = []

    v4 = json.load(open(args.v4))
    for r in v4:
        bruto.append({"Pregunta": r.get("Pregunta"), "Respuesta": r.get("Respuesta"),
                      "Razonamiento_Complejo": r.get("Razonamiento_Complejo") or None,
                      "Archivo_fuente": r.get("Archivo_fuente") or "v4", "_g": "v4"})
    print(f"  v4         {len(v4):7d}")

    n = 0
    for l in open(args.mcq_v5):
        if not l.strip():
            continue
        r = json.loads(l)
        bruto.append({"Pregunta": r["Pregunta"], "Respuesta": r["Respuesta"],
                      "Razonamiento_Complejo": r["Razonamiento_Complejo"],
                      "Archivo_fuente": r.get("Archivo_fuente", "mcq_v5"),
                      "_g": "mcq_v5"})
        n += 1
    print(f"  MCQ v5     {n:7d}")

    v6 = [] if args.sin_pubmed else json.load(open(args.v6))
    n6 = collections.Counter()
    if args.sin_pubmed:
        print("  PubMed v6        -   (excluido por --sin_pubmed)")
    for r in v6:
        if r.get("kind") in ("C", "mcq", "mcq_razonada"):
            continue                      # van por gen/cot_v6.jsonl, con CoT
        u, a = de_v6_mensajes(r)
        if not u or not a:
            n6["sin_mensajes"] += 1
            continue
        bruto.append({"Pregunta": u, "Respuesta": a, "Razonamiento_Complejo": None,
                      "Archivo_fuente": f"pubmed_v6_{r.get('kind')}", "_g": "pubmed_v6"})
        n6["ok"] += 1
    print(f"  PubMed v6  {n6['ok']:7d}" + (f"   ({n6['sin_mensajes']} sin mensajes)"
                                           if n6["sin_mensajes"] else ""))

    n = 0
    for l in open(args.mcq_v6):
        if not l.strip():
            continue
        r = json.loads(l)
        bruto.append({"Pregunta": r["Pregunta"], "Respuesta": r["Respuesta"],
                      "Razonamiento_Complejo": r["Razonamiento_Complejo"],
                      "Archivo_fuente": "mcq_v6_pubmed", "_g": "mcq_v6"})
        n += 1
    print(f"  MCQ v6     {n:7d}")

    for ruta, grupo, fuente in [(args.mcq_v6_teacher, "mcq_teacher", "mcq_v6_teacher"),
                                (args.mcq_noto, "mcq_noto", "mcq_noto_train")]:
        if not os.path.isfile(ruta):
            print(f"  {grupo:11s}{'-':>7s}   (falta {ruta}, se omite)")
            continue
        k = 0
        for l in open(ruta):
            if not l.strip():
                continue
            r = json.loads(l)
            bruto.append({"Pregunta": r["Pregunta"], "Respuesta": r["Respuesta"],
                          "Razonamiento_Complejo": r["Razonamiento_Complejo"],
                          "Archivo_fuente": r.get("Archivo_fuente", fuente),
                          "_g": grupo})
            k += 1
        print(f"  {grupo:11s}{k:7d}")
    print(f"  {'TOTAL bruto':11s}{len(bruto):7d}\n")

    # ---------------- filtros ----------------
    fuera = collections.Counter()
    vistos = {}
    limpio = []
    for r in bruto:
        g = r["_g"]
        if not (r["Pregunta"] or "").strip() or not (r["Respuesta"] or "").strip():
            fuera[f"{g}:sin_pregunta_o_respuesta"] += 1
            continue
        txt = (r["Pregunta"] or "") + (r["Respuesta"] or "") + (r["Razonamiento_Complejo"] or "")
        if "<think>" in txt or "</think>" in txt:
            fuera[f"{g}:think_suelto"] += 1
            continue
        if g.startswith("mcq") and not RE_LINEA.search(r["Respuesta"][-120:]):
            fuera[f"{g}:sin_linea_respuesta"] += 1
            continue
        k = norm(r["Pregunta"])[:300]
        if k in vistos:
            fuera[f"{g}:duplicado_de_{vistos[k]}"] += 1
            continue
        est = (len(tok(r["Pregunta"], add_special_tokens=False).input_ids)
               + len(tok(r["Respuesta"], add_special_tokens=False).input_ids)
               + len(tok(r["Razonamiento_Complejo"] or "", add_special_tokens=False).input_ids)
               + OV)
        if est > args.limite - 200:            # cerca del limite: medir de verdad
            est = render_tok(r["Pregunta"], r["Razonamiento_Complejo"] or "",
                             r["Respuesta"])
        if est > args.limite:
            fuera[f"{g}:excede_{args.limite}"] += 1
            continue
        vistos[k] = g
        r["_tok"] = est
        limpio.append(r)

    print(">>> descartes")
    for k, v in fuera.most_common():
        print(f"    {k:38s} {v:6d}")
    print(f"\n>>> {len(limpio)} registros ({len(bruto)-len(limpio)} descartados)")

    grupos = collections.Counter(r["_g"] for r in limpio)
    toks = collections.Counter()
    concot = collections.Counter()
    for r in limpio:
        toks[r["_g"]] += r["_tok"]
        if r["Razonamiento_Complejo"]:
            concot[r["_g"]] += 1
    T = sum(toks.values())
    print(f"\n{'grupo':12s}{'n':>8s}{'% reg':>8s}{'% tok':>8s}{'con CoT':>9s}{'tok/ej':>8s}")
    for g in ["v4", "pubmed_v6", "mcq_v5", "mcq_v6", "mcq_teacher", "mcq_noto"]:
        if not grupos[g]:
            continue
        print(f"{g:12s}{grupos[g]:8d}{grupos[g]/len(limpio):8.1%}{toks[g]/T:8.1%}"
              f"{concot[g]:9d}{toks[g]/grupos[g]:8.0f}")
    nc = sum(concot.values())
    print(f"\n  con razonamiento: {nc} registros ({nc/len(limpio):.1%}) · "
          f"{sum(toks[g] for g in concot)/T:.1%} de los tokens")
    L = sorted(r["_tok"] for r in limpio)
    print(f"  tokens/ejemplo: p50={L[len(L)//2]} p90={L[int(.9*len(L))]} "
          f"p99={L[int(.99*len(L))]} max={L[-1]}  (limite {args.limite})")

    if args.dry_run:
        print("\n(DRY-RUN: nada escrito)")
        return

    import random
    final = [{k: v for k, v in r.items() if not k.startswith("_")} for r in limpio]
    for r in final:
        if r["Razonamiento_Complejo"] is None:
            del r["Razonamiento_Complejo"]
    random.Random(args.semilla).shuffle(final)
    os.makedirs(os.path.dirname(args.salida) or ".", exist_ok=True)
    with open(args.salida, "w") as fh:
        json.dump(final, fh, ensure_ascii=False)
    print(f"\n✓ {len(final)} registros -> {args.salida} "
          f"({os.path.getsize(args.salida)/1e6:.0f} MB)")


if __name__ == "__main__":
    main()
