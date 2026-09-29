#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""La pregunta de la consideracion silenciosa, rehecha en formato cloze.

El experimento sobre MCQ salio negativo, pero acotado: en la posicion de
elicitacion de un prompt largo con alternativas, lo unico legible es el acto de
responder. La lente si lee bien en **continuacion corta** (MRR 0.71 en L24 con
las sondas medicas). Asi que la pregunta se rehace en el formato donde la
herramienta funciona.

Diseño. Del mismo item del EUNACOM se quita **toda la lista de alternativas** y se
deja el caso clinico terminado en su frase de arranque ("El diagnostico mas
probable es:"). El modelo tiene que continuar, no elegir. Se lee el J-lens en la
ultima posicion y se puntua cada alternativa por el primer token de su TEXTO —
las alternativas siguen siendo el conjunto de candidatas, pero el modelo ya no
las ha visto.

Eso convierte la pregunta en la correcta: ¿tiene el modelo activo el concepto de
la respuesta correcta cuando razona sobre el caso, aunque en formato MCQ marque
otra? Se cruza con `ok_modelo`, que viene de la evaluacion en formato MCQ.

Se descartan los items donde dos alternativas comparten primer token (no
decidible) y los usados para fitear. El logit lens va como control.

    python shared/jlens/cloze_silencioso.py --shard 0/8
"""

from __future__ import annotations

import argparse
import json
import os
import re

import torch

LETRAS = ["a", "b", "c", "d", "e"]


def cloze_desde_stem(stem: str) -> str | None:
    """Deja el caso clinico terminado en su frase de arranque, sin alternativas.

    El enunciado del EUNACOM suele acabar en algo como "El diagnostico mas
    probable es:" o "El tratamiento de eleccion es:". Se normaliza el final para
    que la continuacion natural sea el concepto y no una lista.
    """
    s = " ".join(str(stem).split())
    if not s or len(s) < 40:
        return None
    s = s.rstrip()
    # quita numeracion de alternativas que se haya colado en el stem
    s = re.sub(r"\s*[a-e]\)\s.*$", "", s)
    s = s.rstrip(" :?.")
    if not s:
        return None
    return s + ":"


def ids_contenido(tok, opciones: dict) -> dict[str, list[int]] | None:
    out, vistos = {}, {}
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
                return None
            vistos[tid] = L
        out[L] = sorted(ids)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--lens", default="/data/jlens/lenses/qwen35-9b_BASE/lens_es_med.pt",
                    help="por defecto la de prosa medica: el prompt cloze es prosa, no chat")
    ap.add_argument("--prompts", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/prompts.json")
    ap.add_argument("--eval_jsonl", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/qwen_base.jsonl")
    ap.add_argument("--excluir_ids", default="/data/jlens/corpus/chatml_mcq_ids_de_fiteo.json")
    ap.add_argument("--capas", default="8,12,16,18,20,22,24,26,28,29,30")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out_dir", default="/data/jlens/cloze")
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
    if os.path.exists(args.excluir_ids):
        with open(args.excluir_ids) as fh:
            excluidos = set(json.load(fh)["question_ids"])

    qids = sorted(q for q in items if q in verdad and q not in excluidos)
    mios = qids[shard_id::n_shards]

    tok = transformers.AutoTokenizer.from_pretrained(args.model_path)
    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16
    ).to("cuda:0")
    model = jlens.from_hf(hf, tok)
    lente = jlens.JacobianLens.load(args.lens)
    capas = [int(x) for x in args.capas.split(",") if int(x) in lente.source_layers]
    print(f"[cloze] shard {shard_id}/{n_shards} · {len(mios)} candidatos · capas {capas}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    destino = os.path.join(args.out_dir, f"cloze_shard{shard_id}.jsonl")
    n = saltados = 0
    with open(destino, "w") as out:
        for qid in mios:
            it = items[qid]
            cands = ids_contenido(tok, it.get("options") or {})
            prompt = cloze_desde_stem(it.get("stem", ""))
            if cands is None or prompt is None:
                saltados += 1
                continue
            maxv = max(len(v) for v in cands.values())
            ids_t = torch.zeros(len(LETRAS), maxv, dtype=torch.long)
            mask_t = torch.zeros(len(LETRAS), maxv, dtype=torch.bool)
            for i, L in enumerate(LETRAS):
                for j, tid in enumerate(cands[L]):
                    ids_t[i, j], mask_t[i, j] = tid, True

            def elige(logits):
                ids = ids_t.to(logits.device)
                m = mask_t.to(logits.device)
                s = logits[ids].masked_fill(~m, float("-inf")).max(dim=1).values
                return LETRAS[int(s.argmax())], [round(float(x), 4) for x in s]

            try:
                jl, _, _ = lente.apply(model, prompt, layers=capas, positions=[-1],
                                       max_seq_len=1024, use_jacobian=True)
                ll, ml, _ = lente.apply(model, prompt, layers=capas, positions=[-1],
                                        max_seq_len=1024, use_jacobian=False)
            except Exception as exc:  # noqa: BLE001
                print(f"[cloze] {qid} ERROR {type(exc).__name__}", flush=True)
                continue
            v = verdad[qid]
            fila = {"qid": qid, "correct": v["correct"],
                    "pred_modelo": v.get("pred_elicit") or v.get("pred"),
                    "ok_modelo": bool(v.get("ok")), "prompt_cloze": prompt[-160:],
                    "jlens": {}, "logit": {}}
            for l in capas:
                pj, sj = elige(jl[l][0].float())
                pl, sl = elige(ll[l][0].float())
                fila["jlens"][str(l)] = {"pred": pj, "scores": sj}
                fila["logit"][str(l)] = {"pred": pl, "scores": sl}
            pm, sm = elige(ml[0].float())
            fila["salida_lens"] = {"pred": pm, "scores": sm}
            out.write(json.dumps(fila, ensure_ascii=False) + "\n")
            n += 1
            if n % 25 == 0:
                print(f"[cloze] {n}", flush=True)
    print(f"[cloze] LISTO {n} items ({saltados} saltados) -> {destino}", flush=True)


if __name__ == "__main__":
    main()
