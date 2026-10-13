#!/usr/bin/env python3
"""
eval_ner_clinico.py — DisTEMIST / SympTEMIST / DrugTEMIST / CANTEMIST / PharmaCoNER
====================================================================================
POR QUE ESTE EXPERIMENTO, Y NO OTRO
Es el test decisivo del unico hallazgo positivo del proyecto. En CasiMedicos-Arg
(§22) d03 le gano al base extrayendo fragmentos, pero sobre textos que los SFT
tenian DENTRO del corpus de entrenamiento. Aqui es la misma tarea —copiar
literalmente los fragmentos de un tipo dado— sobre texto que no ha visto nadie:
notas clinicas reales (`casos_clinicos_cardiologia1`, `cc_onco1006`), no prosa
de examen.

    si d03 vuelve a ganar  -> la mejora estructural es real y generaliza
    si no                  -> la victoria de §22 era familiaridad con el texto

Y son varias replicas independientes del mismo test (enfermedades, sintomas,
farmacos, neoplasias, proteinas) a coste marginal casi cero.

DE DONDE SALEN LOS DATOS
Los repos traen script de carga, que `datasets` ya no soporta, PERO los .conll
estan como ficheros sueltos en el repo. El script solo era un cargador: se bajan
con hf_hub_download y se parsean aqui. No hace falta Zenodo.

    formato: token \\t doc_id \\t ini_fin \\t etiqueta_BIO

LA METRICA, Y POR QUE AQUI SI VALE LA EXACTA
En CasiMedicos-Arg los spans son frases enteras y exigir limites exactos
penalizaba una coma, asi que la principal era el F1 por token. Aqui las
menciones son cortas (1-3 tokens) y el limite exacto ES la tarea: `F1 de span
exacto` es la metrica estandar de NER y la que publican los papers. Se reporta
esa como principal y la de token como referencia laxa.

Las menciones devueltas que no aparecen literalmente en el texto se cuentan como
`no_literal` y NO puntuan: son alucinacion.

Uso:
  python3 tools/eval_ner_clinico.py --repo <modelo> --dataset distemist \\
      --salida eval_out/ner/base_distemist.jsonl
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

# v2: fase 1 corregida (ver presupuesto_forzado). v1 = @cdd58ed.
PRESUPUESTO_VERSION = "v2"

# repo del .conll, etiqueta BIO, y como se le nombra la entidad al modelo
FUENTES = {
    "distemist":   ("Rodrigo1771/distemist-ner",   "ENFERMEDAD",
                    "ENFERMEDADES (diagnosticos, patologias, trastornos)"),
    "symptemist":  ("Rodrigo1771/symptemist-ner",  "SINTOMA",
                    "SINTOMAS Y SIGNOS clinicos"),
    "drugtemist":  ("Rodrigo1771/drugtemist-ner",  "FARMACO",
                    "FARMACOS y medicamentos"),
    "cantemist":   ("PlanTL-GOB-ES/cantemist-ner", "MORFOLOGIA_NEOPLASIA",
                    "MORFOLOGIAS DE NEOPLASIA (tipos histologicos de tumor)"),
}

PROMPT = """Extrae del siguiente texto clínico todas las menciones de {que}.

Copia cada mención LITERALMENTE como aparece en el texto, sin reformular, sin
corregir y sin añadir palabras. Si una mención aparece varias veces, inclúyela
una sola vez.

TEXTO:
{texto}

Devuelve SOLO un JSON:
{{"menciones": ["mención literal", ...]}}"""


def norm(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9ñ ]+", " ", t)).strip()


def salvar_json(s):
    """Recupera un JSON truncado descartando el ultimo elemento incompleto.
    El base agota el presupuesto a media lista y sin esto puntuaria cero."""
    cands = [i + 1 for i, c in enumerate(s) if c in '"]}']
    for corte in reversed(cands):
        t = s[:corte].rstrip().rstrip(",")
        for suf in ("", "]}", '"]}', "}", "]"):
            try:
                j = json.loads(t + suf)
            except Exception:
                continue
            if isinstance(j, dict) and "menciones" in j:
                return j
    return None


def cargar_conll(repo, etiqueta, split):
    """Agrupa el .conll por DOCUMENTO (no por frase): el modelo ve la nota
    entera, que es la unidad realista y la que da mas menciones por prompt."""
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(repo, f"{split}.conll", repo_type="dataset")
    docs = collections.OrderedDict()
    for linea in open(p, encoding="utf-8"):
        c = linea.rstrip("\n").split("\t")
        if len(c) < 4:
            continue
        tok, doc, lab = c[0], c[1], c[3].strip()
        docs.setdefault(doc, {"toks": [], "labs": []})
        docs[doc]["toks"].append(tok)
        docs[doc]["labs"].append(lab)
    salida = []
    for doc, d in docs.items():
        # BIO -> menciones de oro, deduplicadas por forma normalizada porque al
        # modelo se le pide cada mencion UNA vez
        oro, cur = [], None
        for t, l in zip(d["toks"], d["labs"]):
            if l == f"B-{etiqueta}":
                if cur:
                    oro.append(cur)
                cur = [t]
            elif l == f"I-{etiqueta}" and cur is not None:
                cur.append(t)
            else:
                if cur:
                    oro.append(cur)
                cur = None
        if cur:
            oro.append(cur)
        salida.append({"id": doc, "toks": d["toks"],
                       "oro": sorted({norm(" ".join(m)) for m in oro if norm(" ".join(m))})})
    return salida


def presupuesto_forzado(llm, prompts, args):
    """Cierre forzado del canal a los N tokens, en dos fases (mecanismo s1).

    fase 1  genera con tope `think_budget` y `stop=[_MARCAS[args.response_format]]`.
    fase 2  segun como termino la fase 1:
              · paro en la marca (cerro SOLO el canal) -> se le deja responder:
                se sigue desde prompt+texto con `respuesta_max`, sin forzar nada;
              · termino por EOS sin marca -> su respuesta ya esta completa
                (modelos sin canal de razonamiento): se respeta tal cual;
              · agoto el presupuesto -> se le ANEXA `\n</think>\n\n` y se le
                deja seguir con `respuesta_max`. El modelo ve un canal cerrado y
                pasa a responder, que es justo lo que no hacia por su cuenta.

    CORREGIDO el 13-oct-2026 (§GRPO-18). La version anterior (@cdd58ed) dejaba
    sin fase 2 a quien cerraba solo (v7: 184/250 documentos sin respuesta) y a
    quien terminaba por EOS le anexaba una marca espuria tras la respuesta, que
    el parser luego descartaba. Eso fabricaba los «colapsos bajo presupuesto».

    Devuelve (textos completos con el canal cerrado, tokens generados, n forzados).
    """
    from vllm import SamplingParams
    marca = _MARCAS[args.response_format]
    o1 = llm.generate(prompts, SamplingParams(
        temperature=0.0, max_tokens=args.think_budget, stop=[marca],
        include_stop_str_in_output=True))

    seguir, idx, textos, n_tok = [], [], [None] * len(prompts), [0] * len(prompts)
    forzados = solos = eos = 0
    for i, (p, o) in enumerate(zip(prompts, o1)):
        c = o.outputs[0]
        n_tok[i] = len(c.token_ids)
        if c.finish_reason == "length":
            # se corta el razonamiento donde iba y se cierra a la fuerza
            textos[i] = c.text + "\n" + marca + "\n\n"
            forzados += 1
        elif marca in c.text:
            textos[i] = c.text          # cerro solo: falta la respuesta
            solos += 1
        else:
            textos[i] = c.text          # EOS: respuesta completa
            eos += 1
            continue
        seguir.append(p + textos[i])
        idx.append(i)
    print(f"  presupuesto {PRESUPUESTO_VERSION}: cerraron solos {solos} · "
          f"EOS sin marca {eos} · forzados {forzados}", flush=True)

    if seguir:
        o2 = llm.generate(seguir, SamplingParams(temperature=0.0,
                                                 max_tokens=args.respuesta_max))
        for j, o in zip(idx, o2):
            textos[j] += o.outputs[0].text
            n_tok[j] += len(o.outputs[0].token_ids)
    return textos, n_tok, forzados


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--response_format", choices=["markdown", "native"], default="native",
                    help="que marca cierra el canal de razonamiento")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dataset", required=True,
                    help="uno o varios separados por coma. Varios en la MISMA "
                         "invocacion reutilizan el motor de vLLM ya cargado: "
                         "arrancarlo cuesta ~2 min por shard, asi que hacer "
                         "3 datasets en 3 procesos tira 4 min por GPU a la "
                         f"basura. Disponibles: {','.join(sorted(FUENTES))}")
    ap.add_argument("--salida", required=True,
                    help="con varios datasets se inserta el nombre antes de "
                         "la extension: base.jsonl -> base_distemist.jsonl")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_new", type=int, default=8192,
                    help="el base no cierra </think> y agota el presupuesto "
                         "razonando; con 2048 fue 12/12 sin JSON en "
                         "CasiMedicos-Arg. Aqui los documentos son mas largos.")
    ap.add_argument("--max_num_seqs", type=int, default=64)
    ap.add_argument("--gpu_util", type=float, default=0.85)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--shard", default="")
    ap.add_argument("--plantilla_de", default="",
                    help="repo del que tomar el chat_template cuando el propio "
                         "modelo no publica uno (p.ej. OpenBioLLM, que es un "
                         "fine-tune de Llama-3 sin plantilla en el repo)")
    ap.add_argument("--think_budget", type=int, default=0,
                    help="0 = libre. >0 fuerza el cierre de </think> a los N "
                         "tokens (mecanismo de la Parte 1). SIN esto la "
                         "comparacion contra el base es NULA: agota los 8192 "
                         "tokens sin cerrar el canal en 246 de 250 documentos "
                         "y su JSON sale vacio, asi que el F1 mide terminacion "
                         "y no extraccion.")
    ap.add_argument("--respuesta_max", type=int, default=4096,
                    help="presupuesto de la respuesta TRAS cerrar el canal. "
                         "Generoso a proposito: DisTEMIST llega a 33 menciones "
                         "por documento y un JSON truncado no puntua.")
    args = ap.parse_args()
    global _MRK
    _MRK = _MARCAS[args.response_format]

    from transformers import AutoTokenizer
    from jinja2 import Template
    from vllm import LLM

    nombres = [x.strip() for x in args.dataset.split(",") if x.strip()]
    for d in nombres:
        if d not in FUENTES:
            raise SystemExit(f"✗ dataset desconocido: {d}")

    tok = AutoTokenizer.from_pretrained(args.repo, token=os.environ.get("HF_TOKEN"))
    ct = tok.chat_template
    if args.plantilla_de or not isinstance(ct, str):
        # algunos repos no publican chat_template (queda en None) o lo dejan en
        # el formato antiguo de lista; Jinja no compila ninguno de los dos.
        if not args.plantilla_de:
            raise SystemExit(f"✗ {args.repo} no publica chat_template usable "
                             f"({type(ct).__name__}); pasa --plantilla_de")
        prestado = AutoTokenizer.from_pretrained(
            args.plantilla_de, token=os.environ.get("HF_TOKEN"))
        ct = prestado.chat_template
        print(f">>> plantilla prestada de {args.plantilla_de}", flush=True)
    tmpl = Template(ct)

    # se prepara TODO antes de cargar el motor, para dimensionar max_model_len
    # una sola vez sobre el prompt mas largo de todos los datasets
    trabajos, mx = [], 0
    for nom in nombres:
        repo_ds, etiqueta, que = FUENTES[nom]
        items = cargar_conll(repo_ds, etiqueta, args.split)
        if args.n:
            items = items[:args.n]
        if args.shard:
            i, N = (int(x) for x in args.shard.split("/"))
            items = items[i::N]
        prompts = [tmpl.render(
            messages=[{"role": "user",
                       "content": PROMPT.format(que=que, texto=" ".join(it["toks"]))}],
            bos_token=tok.bos_token, eos_token=tok.eos_token,
            add_generation_prompt=True) for it in items]
        mx = max([mx] + [len(tok(p, add_special_tokens=False).input_ids)
                         for p in prompts])
        n_oro = sum(len(it["oro"]) for it in items)
        print(f">>> {nom}: {len(items)} docs · {n_oro} menciones de oro "
              f"({etiqueta})", flush=True)
        trabajos.append((nom, items, prompts))

    mml = mx + (args.think_budget + args.respuesta_max
                if args.think_budget else args.max_new) + 64
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(args.repo, token=os.environ.get("HF_TOKEN"))
    tope = getattr(cfg, "max_position_embeddings", 0) or 0
    if tope and mml > tope:
        # limite duro de la arquitectura: se recorta el presupuesto de salida,
        # nunca el prompt. Queda registrado para poder informarlo.
        print(f">>> AVISO: max_model_len {mml} > max_position_embeddings {tope}"
              f"; se recorta a {tope} (salida disponible: {tope - mx - 64} tok)",
              flush=True)
        mml = tope
        disp = tope - mx - 64
        if args.think_budget:
            args.respuesta_max = min(args.respuesta_max, disp - args.think_budget)
        else:
            args.max_new = min(args.max_new, disp)
    print(f">>> prompt max={mx} -> max_model_len={mml}", flush=True)
    llm = LLM(model=args.repo, tensor_parallel_size=1,
              gpu_memory_utilization=args.gpu_util, max_model_len=mml,
              max_num_seqs=args.max_num_seqs, language_model_only=True,
              trust_remote_code=True)

    for nom, items, prompts in trabajos:
        ruta = args.salida
        if len(trabajos) > 1:
            raiz, ext = os.path.splitext(args.salida)
            ruta = f"{raiz}_{nom}{ext}"
        una_tanda(llm, nom, items, prompts, ruta, args)


def una_tanda(llm, nombre_ds, items, prompts, ruta_salida, args):
    from vllm import SamplingParams
    if not args.think_budget:
        outs = llm.generate(prompts, SamplingParams(temperature=0.0,
                                                    max_tokens=args.max_new))
        textos = [o.outputs[0].text for o in outs]
        n_tok = [len(o.outputs[0].token_ids) for o in outs]
        forzados = 0
    else:
        textos, n_tok, forzados = presupuesto_forzado(llm, prompts, args)
    print(f"  cierres forzados: {forzados}/{len(prompts)}", flush=True)

    est = collections.Counter()
    TPe = FPe = FNe = 0          # span exacto
    TPt = FPt = FNt = 0          # token (laxo)
    os.makedirs(os.path.dirname(ruta_salida) or ".", exist_ok=True)
    fh = open(ruta_salida, "w", encoding="utf-8")
    for it, txt, ntk in zip(items, textos, n_tok):
        cuerpo = txt.split(_MRK, 1)[1] if _MRK in txt else txt
        m = re.search(r"\{.*\}", cuerpo, re.S)
        pred, hay = [], False
        if m:
            try:
                j = json.loads(m.group(0))
            except Exception:
                j = salvar_json(m.group(0))
                est["json_salvado" if j else "json_invalido"] += 1
            if j:
                hay = True
                pred = [str(x) for x in (j.get("menciones") or [])]
        else:
            est["sin_json"] += 1
        est["cerro_think"] += int(_MRK in txt)
        est["json_ok"] += int(hay)

        texto_norm = norm(" ".join(it["toks"]))
        limpio, n_nolit = set(), 0
        for men in pred:
            mn = norm(men)
            if not mn:
                continue
            if mn not in texto_norm:      # alucinacion: no esta en el texto
                est["no_literal"] += 1
                n_nolit += 1
                continue
            limpio.add(mn)
        oro = set(it["oro"])

        # exacto: la mencion normalizada coincide con una de oro
        tpe = len(limpio & oro)
        TPe += tpe; FPe += len(limpio - oro); FNe += len(oro - limpio)
        # laxo: solape a nivel de token, agregando todas las menciones
        pt = {w for mn in limpio for w in mn.split()}
        ot = {w for mn in oro for w in mn.split()}
        TPt += len(pt & ot); FPt += len(pt - ot); FNt += len(ot - pt)

        fh.write(json.dumps({"id": it["id"], "pred": sorted(limpio),
                             "oro": sorted(oro), "json_ok": hay,
                             "cerro_think": _MRK in txt,
                             "exacto": [tpe, len(limpio - oro), len(oro - limpio)],
                             "no_literal": n_nolit,
                             "n_tok_gen": ntk,
                             # sin el crudo no hay forma de diagnosticar por
                             # que un modelo deja de emitir JSON: con
                             # --think_budget v7 pasa de 250 a 69 respuestas
                             # parseables y hay que poder ver que emite
                             "raw": txt[-800:]},
                            ensure_ascii=False) + "\n")
    fh.close()

    def prf(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    print(f"\n=== {args.repo} · {nombre_ds} ({len(items)} docs)")
    print(f"  cerro </think>: {est['cerro_think']}/{len(items)}"
          f"   JSON utilizable: {est['json_ok']}/{len(items)}")
    for k, v in est.most_common():
        if k not in ("cerro_think", "json_ok"):
            print(f"  {k}: {v}")
    p, r, f = prf(TPe, FPe, FNe)
    print(f"\n  span EXACTO (metrica estandar de NER)   P={p:.3f} R={r:.3f} F1={f:.3f}")
    p, r, f = prf(TPt, FPt, FNt)
    print(f"  token (laxo, referencia)                P={p:.3f} R={r:.3f} F1={f:.3f}")
    print(f"  -> {ruta_salida}", flush=True)


if __name__ == "__main__":
    main()
