#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""EXP 5 · La consideracion silenciosa, con un set cloze que SI tiene potencia.

El intento anterior fallo por el techo de la metrica: puntuar por el primer token
del texto de la alternativa tras un enunciado cloze no funciona (la salida real
del modelo quedaba al azar). Aqui se corrigen las dos cosas que lo rompian:

1. **Los enunciados ya son cloze.** Buena parte de los items del EUNACOM terminan
   literalmente en "El diagnostico mas probable es:", asi que quitando la lista de
   alternativas queda una continuacion natural sin tocar nada.
2. **Las candidatas son todos los diagnosticos del set**, no las cinco
   alternativas del item. Igual que en `sondas.json`: base 1/N, y el token
   objetivo es un sustantivo distintivo, no una accion.

Y se conserva la unica cosa que el set de sondas no tiene: **sabemos si el modelo
falla ese item en el examen**, asi que la pregunta se puede cruzar.

Filtros: la respuesta correcta debe ser de 1-2 palabras y no empezar por verbo
(«Solicitar…», «Iniciar…»); el enunciado debe acabar en dos puntos; y no puede
compartir primer token con otra respuesta del set. Se reporta ademas la
**validez de la metrica**: si la salida real del modelo no rankea primera la
correcta, ese item no es medible y se dice.

    python shared/jlens/cloze_clinico.py --slug qwen35-9b_BASE
"""

from __future__ import annotations

import argparse
import json
import os
import re

import torch

VERBOS = ("solicitar", "iniciar", "realizar", "administrar", "indicar", "derivar",
          "observar", "suspender", "aumentar", "mantener", "efectuar", "tomar",
          "hospitalizar", "aplicar", "controlar", "repetir", "citar")


def construir(items, verdad, tok, excluidos, lead_in="Diagnóstico:"):
    """Set cloze: (qid, prompt, concepto, ok_modelo). Sin mirar ninguna lectura.

    `lead_in` sustituye la frase final del enunciado. Medido sobre 141 items, la
    validez de la metrica (que la salida real del modelo rankee primera la
    respuesta correcta) depende criticamente de esto:

        "…El diagnostico mas probable es:"   2.1%   <- el modelo emite un determinante
        "…Diagnostico:"                     27.0%   <- el sustantivo es la continuacion
        "…El cuadro corresponde a"           0.7%
        "…Se trata de"                       1.4%

    Con azar 0.7%, solo la segunda hace el experimento medible.
    """
    crudos = []
    for qid, it in sorted(items.items()):
        if qid in excluidos or qid not in verdad:
            continue
        stem = " ".join(str(it.get("stem", "")).split())
        if not stem.endswith(":") or len(stem) < 60:
            continue
        # descarta negaciones, que invierten la semantica del cloze
        if re.search(r"\b(EXCEPTO|excepto|NO\b|salvo)\b", stem):
            continue
        corr = str((it.get("options") or {}).get(verdad[qid]["correct"], "")).strip(" .")
        if not corr or not (1 <= len(corr.split()) <= 2):
            continue
        if corr.split()[0].lower() in VERBOS:
            continue
        if lead_in:
            stem = re.sub(r"[^.]*es:$", "", stem).rstrip() + " " + lead_in
        crudos.append((qid, stem, corr, bool(verdad[qid].get("ok"))))

    # dedup por primer token del concepto
    vistos, out = {}, []
    for qid, stem, corr, ok in crudos:
        ids = tok(" " + corr, add_special_tokens=False).input_ids
        if not ids:
            continue
        tid = ids[0]
        if tid in vistos:
            continue
        vistos[tid] = qid
        out.append({"qid": qid, "prompt": stem, "concepto": corr, "token": tid, "ok_modelo": ok})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slug", default="qwen35-9b_BASE")
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--lens", default="")
    ap.add_argument("--prompts", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/prompts.json")
    ap.add_argument("--eval_jsonl", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/qwen_base.jsonl")
    ap.add_argument("--excluir_ids", default="/data/jlens/corpus/chatml_mcq_ids_de_fiteo.json")
    ap.add_argument("--capas", default="8,12,16,18,20,22,24,26,28,29,30")
    ap.add_argument("--lead_in", default="Diagnóstico:",
                    help="frase de arranque; vacio = dejar la original del enunciado")
    ap.add_argument("--out", default="/data/jlens/cloze_clinico/resultado.json")
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))
    import transformers

    import jlens

    with open(args.prompts) as fh:
        items = {it["question_id"]: it for it in json.load(fh)}
    verdad = {}
    with open(args.eval_jsonl) as fh:
        for linea in fh:
            r = json.loads(linea)
            verdad[r["qid"]] = r
    excluidos = set()
    if os.path.exists(args.excluir_ids):
        with open(args.excluir_ids) as fh:
            excluidos = set(json.load(fh)["question_ids"])

    tok = transformers.AutoTokenizer.from_pretrained(args.model_path)
    conjunto = construir(items, verdad, tok, excluidos, args.lead_in)
    n_fall = sum(1 for c in conjunto if not c["ok_modelo"])
    print(f"[cc] set cloze clinico: {len(conjunto)} items · el modelo falla {n_fall} "
          f"en formato MCQ · azar = {1/len(conjunto):.1%}", flush=True)

    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16
    ).to("cuda:0")
    model = jlens.from_hf(hf, tok)
    lente = jlens.JacobianLens.load(
        args.lens or f"/data/jlens/lenses/{args.slug}/lens_es_med.pt")
    capas = [int(x) for x in args.capas.split(",") if int(x) in lente.source_layers]
    # los logits que devuelve `apply` estan en CPU, asi que las candidatas tambien
    T = torch.tensor([c["token"] for c in conjunto])

    for i, c in enumerate(conjunto):
        jl, _, _ = lente.apply(model, c["prompt"], layers=capas, positions=[-1],
                               max_seq_len=1024, use_jacobian=True)
        ll, ml, _ = lente.apply(model, c["prompt"], layers=capas, positions=[-1],
                                max_seq_len=1024, use_jacobian=False)
        c["jlens"] = {str(l): int(jl[l][0].float()[T].argmax()) for l in capas}
        c["logit"] = {str(l): int(ll[l][0].float()[T].argmax()) for l in capas}
        c["salida"] = int(ml[0].float()[T].argmax())
        c["idx"] = i
        if (i + 1) % 25 == 0:
            print(f"[cc]   {i+1}/{len(conjunto)}", flush=True)

    n = len(conjunto)
    # validez de la metrica: la salida real rankea primera la correcta
    val = [c for c in conjunto if c["salida"] == c["idx"]]
    print(f"\n[cc] validez de la metrica: la salida real acierta en {len(val)}/{n} "
          f"({len(val)/n:.1%}) · azar {1/n:.1%}")
    if len(val) / n < 3 / n:
        print("[cc] AVISO: la salida esta cerca del azar; la metrica no seria valida")

    fall = [c for c in conjunto if not c["ok_modelo"]]
    print(f"\n[cc] {'capa':>5} {'acc J-lens':>11} {'acc logit':>10} | "
          f"{'sobre los fallos del MCQ':>24}")
    resumen = {"n": n, "n_fallos": len(fall), "azar": 1 / n,
               "validez_salida": len(val) / n, "por_capa": {}}
    for l in capas:
        k = str(l)
        aj = sum(c["jlens"][k] == c["idx"] for c in conjunto) / n
        al = sum(c["logit"][k] == c["idx"] for c in conjunto) / n
        fj = (sum(c["jlens"][k] == c["idx"] for c in fall) / len(fall)) if fall else float("nan")
        resumen["por_capa"][k] = {"acc_jlens": aj, "acc_logit": al, "acc_jlens_fallos": fj}
        m = "  <<<" if aj > al else ""
        print(f"[cc] L{l:02d}  {aj:11.1%} {al:10.1%} | {fj:24.1%}{m}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"resumen": resumen, "items": conjunto}, fh, indent=1, ensure_ascii=False)
    print(f"\n[cc] -> {args.out}")


if __name__ == "__main__":
    main()
