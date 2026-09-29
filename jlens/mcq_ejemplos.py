#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extrae ejemplos cualitativos del J-lens sobre preguntas del EUNACOM.

Complementa los resultados cuantitativos (que son negativos para la hipotesis
de la consideracion silenciosa) mostrando **que lee de verdad la lente** durante
una pregunta de seleccion multiple. Segun lo medido, no lee la alternativa
elegida; lo interesante es entonces si lee los *conceptos clinicos* del caso.

Criterios de seleccion, fijados ANTES de mirar las lecturas para no acabar
cazando casos favorables:

  acierta_facil   el modelo acierta con confianza >= 0.9   (linea base limpia)
  acierta_dificil el modelo acierta con confianza <= 0.5   (decision reñida)
  falla_seguro    el modelo falla con confianza >= 0.7     (error confiado)
  falla_dudoso    el modelo falla con confianza <= 0.4     (error inseguro)
  discrepa        el elicit y el parser de texto discrepan (agree_text False)

Se toman los N primeros de cada grupo por orden de qid — sin mirar la lectura.

Salida: para cada item, el top-k del J-lens y del logit lens en la ULTIMA
posicion capa por capa, mas una rejilla capa x posicion (las ultimas posiciones)
en el estilo de la figura del paper.

    python shared/jlens/mcq_ejemplos.py --n_por_grupo 4
"""

from __future__ import annotations

import argparse
import json
import os

import torch

SUFIJO = "\n\nRespuesta: ("

GRUPOS = {
    "acierta_facil":   lambda r: r["ok"] and r.get("confidence", 0) >= 0.9,
    "acierta_dificil": lambda r: r["ok"] and r.get("confidence", 1) <= 0.5,
    "falla_seguro":    lambda r: not r["ok"] and r.get("confidence", 0) >= 0.7,
    "falla_dudoso":    lambda r: not r["ok"] and r.get("confidence", 1) <= 0.4,
    "discrepa":        lambda r: not r.get("agree_elic_text", True),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--lens", default="/data/jlens/lenses/qwen35-9b_BASE/lens_chatml_mcq_256.pt")
    ap.add_argument("--lens_alt", default="/data/jlens/lenses/qwen35-9b_BASE/lens_es_med.pt",
                    help="segunda lente para contrastar (prosa medica)")
    ap.add_argument("--prompts", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/prompts.json")
    ap.add_argument("--eval_jsonl", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/qwen_base.jsonl")
    ap.add_argument("--excluir_ids", default="/data/jlens/corpus/chatml_mcq_ids_de_fiteo.json")
    ap.add_argument("--n_por_grupo", type=int, default=4)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--capas", default="4,8,12,16,18,20,22,24,26,28,30")
    ap.add_argument("--slice_posiciones", type=int, default=14)
    ap.add_argument("--out", default="/data/jlens/ejemplos/ejemplos.json")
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

    # --- seleccion, sin mirar ninguna lectura ------------------------------
    elegidos: list[tuple[str, str]] = []
    for grupo, cond in GRUPOS.items():
        n = 0
        for qid in sorted(verdad):
            if qid in excluidos or qid not in items:
                continue
            if any(qid == q for q, _ in elegidos):
                continue
            try:
                if cond(verdad[qid]):
                    elegidos.append((qid, grupo))
                    n += 1
            except Exception:  # noqa: BLE001
                continue
            if n >= args.n_por_grupo:
                break
        print(f"[sel] {grupo}: {n}")
    print(f"[sel] {len(elegidos)} items en total", flush=True)

    tok = transformers.AutoTokenizer.from_pretrained(args.model_path)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16
    ).to("cuda:0")
    model = jlens.from_hf(hf, tok)
    lentes = {"chatml256": jlens.JacobianLens.load(args.lens)}
    if args.lens_alt and os.path.exists(args.lens_alt):
        lentes["es_med"] = jlens.JacobianLens.load(args.lens_alt)
    capas = [int(x) for x in args.capas.split(",")]

    def top_tokens(logits: torch.Tensor, k: int) -> list[str]:
        return [tok.decode([i]).strip() or "·"
                for i in logits.float().topk(k).indices.tolist()]

    salida = []
    for idx, (qid, grupo) in enumerate(elegidos):
        it, v = items[qid], verdad[qid]
        prompt = it["prompt"] + SUFIJO
        fila = {
            "qid": qid, "grupo": grupo, "stem": it.get("stem", ""),
            "opciones": it.get("options", {}), "correcta": v["correct"],
            "pred_modelo": v.get("pred_elicit") or v.get("pred"),
            "ok": bool(v.get("ok")), "confianza": v.get("confidence"),
            "respuesta_texto": (v.get("response") or "")[:600],
            "lecturas": {},
        }
        for nombre, lente in lentes.items():
            caps = [l for l in capas if l in lente.source_layers]
            jl, _, _ = lente.apply(model, prompt, layers=caps, positions=[-1],
                                   max_seq_len=1024, use_jacobian=True)
            ll, ml, _ = lente.apply(model, prompt, layers=caps, positions=[-1],
                                    max_seq_len=1024, use_jacobian=False)
            fila["lecturas"][nombre] = {
                "jlens": {str(l): top_tokens(jl[l][0], args.topk) for l in caps},
                "logit": {str(l): top_tokens(ll[l][0], args.topk) for l in caps},
                "modelo": top_tokens(ml[0], args.topk),
            }
        salida.append(fila)
        print(f"[ej] {idx+1}/{len(elegidos)} {qid} ({grupo})", flush=True)

    # --- rejilla capa x posicion para los dos primeros de cada grupo -------
    rejillas = []
    lente = lentes["chatml256"]
    caps = [l for l in capas if l in lente.source_layers]
    vistos: dict[str, int] = {}
    for qid, grupo in elegidos:
        if vistos.get(grupo, 0) >= 1:
            continue
        vistos[grupo] = vistos.get(grupo, 0) + 1
        prompt = items[qid]["prompt"] + SUFIJO
        jl, _, ids = lente.apply(model, prompt, layers=caps, positions=None,
                                 max_seq_len=1024, use_jacobian=True)
        n_pos = ids.shape[1]
        pos = list(range(max(0, n_pos - args.slice_posiciones), n_pos))
        rejillas.append({
            "qid": qid, "grupo": grupo,
            "tokens": [tok.decode([int(ids[0, p])]) for p in pos],
            "posiciones": pos,
            "grid": {str(l): [top_tokens(jl[l][p], 1)[0] for p in pos] for l in caps},
        })
        print(f"[rejilla] {qid} · {len(pos)} posiciones x {len(caps)} capas", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"capas": capas, "ejemplos": salida, "rejillas": rejillas},
                  fh, indent=1, ensure_ascii=False)
    print(f"\n[ej] -> {args.out}")


if __name__ == "__main__":
    main()
