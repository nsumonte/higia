#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""¿Considera el modelo la alternativa correcta antes de verbalizar una incorrecta?

Sobre el set MCQ, donde ya hay ground truth y la eleccion real del modelo
(`eval/*.jsonl` trae `correct`, `pred_elicit`, `ok` y los `scores` por letra).

Metodo. Se arma el prompt con el sufijo de elicitacion (`\\n\\nRespuesta: (`), se
corre un forward y se captura el residual en la **ultima posicion** de cada
capa. Para cada capa se aplica el J-lens y se leen los logits de las letras
`a`-`e`; eso da, capa por capa, que alternativa esta "activa" en el sentido del
transporte. El logit lens corre en paralelo como control.

La pregunta se responde sobre el subconjunto que el modelo **falla**: si en las
capas intermedias la alternativa correcta gana con frecuencia mayor que en la
salida, el modelo la tenia disponible y la perdio. Se reportan:

  acc_por_capa      fraccion de items donde el J-lens elige la correcta
  recuperacion      idem, restringido a los items que el modelo falla
  vuelco            items correctos en la capa l que acaban mal (y viceversa)

Sesgo a evitar: se **excluyen los question_id usados para fitear** la lente de
chatml (`chatml_mcq_ids_de_fiteo.json`), porque leer con una lente linealizada
sobre las mismas preguntas que se estan midiendo inflaria el resultado.

    python shared/jlens/mcq_silencioso.py --shard 0/8 --lens <lente.pt>
"""

from __future__ import annotations

import argparse
import json
import os

import torch

SUFIJO = "\n\nRespuesta: ("
LETRAS = ["a", "b", "c", "d", "e"]


def ids_de_letras(tok) -> dict[str, list[int]]:
    """Ids plausibles del token de cada letra tras '('."""
    out = {}
    for L in LETRAS:
        ids = set()
        for v in (L, L.upper()):
            t = tok(v, add_special_tokens=False).input_ids
            if t:
                ids.add(t[0])
        out[L] = sorted(ids)
    return out


def ids_de_contenido(tok, opciones: dict) -> dict[str, list[int]] | None:
    """Ids del primer token del TEXTO de cada alternativa.

    Motivo: leer la letra `a`-`e` es la sonda equivocada para el J-lens. Las
    letras son fichas sin contenido semantico, y de hecho el readout sale
    degenerado en L08-L18 — justo donde el J-lens gana 4-12x al logit lens
    leyendo *conceptos*. Si la hipotesis de la consideracion silenciosa es
    cierta, lo que deberia estar activo es el **concepto** de la alternativa
    ("Amoxicilina"), no su etiqueta.

    Devuelve None si dos alternativas comparten el primer token, porque entonces
    el item no es decidible con esta metrica.
    """
    out: dict[str, list[int]] = {}
    vistos: dict[int, str] = {}
    for L in LETRAS:
        texto = opciones.get(L)
        if not texto:
            return None
        ids = set()
        for v in (" " + str(texto).strip(), str(texto).strip()):
            t = tok(v, add_special_tokens=False).input_ids
            if t:
                ids.add(t[0])
        for tid in ids:
            if tid in vistos and vistos[tid] != L:
                return None  # colision entre alternativas
            vistos[tid] = L
        out[L] = sorted(ids)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--lens", required=True)
    ap.add_argument("--prompts", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/prompts.json")
    ap.add_argument("--eval_jsonl", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/qwen_base.jsonl")
    ap.add_argument("--excluir_ids", default="/data/jlens/corpus/chatml_mcq_ids_de_fiteo.json")
    ap.add_argument("--capas", default="8,12,16,18,20,22,24,26,28,29,30")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--max_seq_len", type=int, default=1024)
    ap.add_argument("--out_dir", default="/data/jlens/mcq")
    ap.add_argument("--modo", default="letra", choices=["letra", "contenido"],
                    help="'letra' lee los tokens a-e; 'contenido' lee el primer token del "
                         "TEXTO de cada alternativa, que es la sonda adecuada para una lente "
                         "que lee conceptos")
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
    shard_id, n_shards = (int(x) for x in args.shard.split("/"))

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
    if args.excluir_ids and os.path.exists(args.excluir_ids):
        with open(args.excluir_ids) as fh:
            excluidos = set(json.load(fh)["question_ids"])

    qids = sorted(q for q in items if q in verdad and q not in excluidos)
    mios = qids[shard_id::n_shards]
    print(f"[mcq] {len(qids)} items utiles ({len(excluidos)} excluidos por fiteo); "
          f"shard {shard_id}/{n_shards} -> {len(mios)}", flush=True)

    tok = transformers.AutoTokenizer.from_pretrained(args.model_path)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16
    ).to("cuda:0")
    model = jlens.from_hf(hf, tok)
    lens = jlens.JacobianLens.load(args.lens)
    capas = [int(x) for x in args.capas.split(",") if int(x) in lens.source_layers]
    letras = ids_de_letras(tok)
    print(f"[mcq] capas {capas} · lente n_prompts={lens.n_prompts}", flush=True)

    def tensores(cands: dict[str, list[int]]):
        maxv = max(len(v) for v in cands.values())
        ids_t = torch.zeros(len(LETRAS), maxv, dtype=torch.long)
        mask_t = torch.zeros(len(LETRAS), maxv, dtype=torch.bool)
        for i, L in enumerate(LETRAS):
            for j, tid in enumerate(cands.get(L, [])):
                ids_t[i, j], mask_t[i, j] = tid, True
        return ids_t, mask_t

    ids_letra, mask_letra = tensores(letras)

    def elige(logits: torch.Tensor, ids_t, mask_t) -> tuple[str, list[float]]:
        ids = ids_t.to(logits.device)
        m = mask_t.to(logits.device)
        s = logits[ids].masked_fill(~m, float("-inf")).max(dim=1).values
        return LETRAS[int(s.argmax())], [round(float(x), 4) for x in s]

    os.makedirs(args.out_dir, exist_ok=True)
    destino = os.path.join(args.out_dir, f"mcq_shard{shard_id}.jsonl")
    n, saltados = 0, 0
    with open(destino, "w") as out:
        for qid in mios:
            if args.modo == "contenido":
                cands = ids_de_contenido(tok, items[qid].get("options") or {})
                if cands is None:
                    saltados += 1
                    continue
                ids_t, mask_t = tensores(cands)
            else:
                ids_t, mask_t = ids_letra, mask_letra
            prompt = items[qid]["prompt"] + SUFIJO
            try:
                jl, _, _ = lens.apply(model, prompt, layers=capas, positions=[-1],
                                      max_seq_len=args.max_seq_len, use_jacobian=True)
                ll, ml, _ = lens.apply(model, prompt, layers=capas, positions=[-1],
                                       max_seq_len=args.max_seq_len, use_jacobian=False)
            except Exception as exc:  # noqa: BLE001
                print(f"[mcq] {qid} ERROR {type(exc).__name__}: {exc}", flush=True)
                continue
            v = verdad[qid]
            fila = {
                "qid": qid,
                "correct": v["correct"],
                "pred_modelo": v.get("pred_elicit") or v.get("pred"),
                "ok_modelo": bool(v.get("ok")),
                "jlens": {}, "logit": {},
            }
            for l in capas:
                letra_j, sj = elige(jl[l][0].float(), ids_t, mask_t)
                letra_l, sl = elige(ll[l][0].float(), ids_t, mask_t)
                fila["jlens"][str(l)] = {"pred": letra_j, "scores": sj}
                fila["logit"][str(l)] = {"pred": letra_l, "scores": sl}
            letra_m, sm = elige(ml[0].float(), ids_t, mask_t)
            fila["salida_lens"] = {"pred": letra_m, "scores": sm}
            out.write(json.dumps(fila, ensure_ascii=False) + "\n")
            n += 1
            if n % 25 == 0:
                print(f"[mcq] {n}/{len(mios)}", flush=True)
    print(f"[mcq] LISTO {n} items ({saltados} saltados por colision entre "
          f"alternativas) -> {destino}", flush=True)


if __name__ == "__main__":
    main()
