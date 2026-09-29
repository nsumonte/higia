#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Trayectoria de conceptos por capa, con el prior del vocabulario restado.

**Por que el intento anterior fallo.** Restringir la lectura a un vocabulario
clinico y tomar el argmax da palabras completas y legibles, pero **fabrica señal
donde no hay ninguna**: en la posicion de elicitacion —donde el modelo va a
emitir una letra— todos los conceptos tienen logprob malisimo y el orden refleja
un **prior fijo del vocabulario**, no el caso. Se comprobo leyendo cuatro casos
clinicos completamente distintos: los cuatro daban
`antihistamínico → vértigo → Escherichia → Streptococcus`. Identico.

Es peor que mostrar tokens crudos, porque el token crudo decia honestamente
«aqui hay formato» (`Option`, `**`, `✅`) y el vocabulario lo disfraza de
`Streptococcus`.

**Los dos arreglos.**

1. **Leer donde el concepto es continuacion plausible**: enunciado clinico
   terminado en «Diagnóstico:». Medido en §7.3b-bis: con esa frase de arranque la
   salida real del modelo rankea primera la correcta el 27% de las veces, contra
   el 2% de «...es:». Ahi el readout significa algo.
2. **Restar el prior**: se puntua tambien un enunciado **neutro** con la misma
   frase de arranque y se reporta la diferencia. Lo que queda es lo que aporta
   **este caso**, no lo que el vocabulario aporta siempre.

Se reporta ademas el rango del concepto correcto por capa, que es la medida
cuantitativa de la trayectoria.

    python shared/jlens/figuras_trayectoria.py --qids EU_0102,EU_1045,EU_0883
"""

from __future__ import annotations

import argparse
import json
import os
import re

import torch

NEUTRO = ("Un paciente adulto acude a consulta por un cuadro clinico de varios dias "
          "de evolucion. Diagnóstico:")


def cloze(stem: str) -> str:
    s = " ".join(str(stem).split())
    s = re.sub(r"[^.]*es:$", "", s).rstrip()
    return s + " Diagnóstico:"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_path", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--lens", default="/data/jlens/lenses/qwen35-9b_BASE/lens_es_med.pt")
    ap.add_argument("--vocab", default="/home/nvidia/higia/shared/jlens/vocabulario_clinico.json")
    ap.add_argument("--prompts", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/prompts.json")
    ap.add_argument("--eval_jsonl", default="/home/nvidia/higia/models/qwen35-9b_BASE/eval/qwen_base.jsonl")
    ap.add_argument("--qids", required=True)
    ap.add_argument("--capas", default="8,12,16,20,22,24,26,28,29,30")
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--out", default="/data/jlens/figuras/trayectoria.json")
    args = ap.parse_args()

    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "4")))
    import transformers

    import jlens

    with open(args.vocab) as fh:
        vocab = json.load(fh)["conceptos"]
    with open(args.prompts) as fh:
        items = {it["question_id"]: it for it in json.load(fh)}
    verdad = {}
    with open(args.eval_jsonl) as fh:
        for linea in fh:
            r = json.loads(linea)
            verdad[r["qid"]] = r

    tok = transformers.AutoTokenizer.from_pretrained(args.model_path)
    seqs, conceptos, vistos = [], [], set()
    for c in vocab:
        q = tok(" " + c, add_special_tokens=False).input_ids
        if q and c not in vistos:
            vistos.add(c)
            conceptos.append(c)
            seqs.append(q)
    print(f"[tr] vocabulario: {len(conceptos)} conceptos (sin deduplicar: aqui se puntua"
          f" palabra completa, asi que compartir primer token no es problema)")

    hf = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16
    ).to("cuda:0")
    model = jlens.from_hf(hf, tok)
    lente = jlens.JacobianLens.load(args.lens)
    capas = [int(x) for x in args.capas.split(",") if int(x) in lente.source_layers]
    dev = next(hf.parameters()).device
    J = {l: lente.jacobians[l].to(dev).float() for l in capas}

    def puntua(prompt: str) -> dict[int, list[float]]:
        """logprob medio por token de cada concepto, por capa, y la salida real."""
        out = {l: [] for l in capas}
        out["salida"] = []
        for q in seqs:
            k = len(q)
            ids = model.encode(prompt + tok.decode(q), max_length=1024 + 8)
            with jlens.ActivationRecorder(model.layers, at=capas) as rec, torch.no_grad():
                o = model.forward(ids)
                hs = o if torch.is_tensor(o) else o[0]
                sel = slice(ids.shape[1] - k - 1, ids.shape[1] - 1)
                qt = torch.tensor(q, device=dev)
                idx = torch.arange(k, device=dev)
                lp = torch.log_softmax(model.unembed(hs[0, sel, :]).float(), -1)
                out["salida"].append(float(lp[idx, qt].mean()))
                for l in capas:
                    h = rec.activations[l][0, sel, :].float()
                    lpl = torch.log_softmax(model.unembed(h @ J[l].T).float(), -1)
                    out[l].append(float(lpl[idx, qt].mean()))
        return out

    print("[tr] puntuando el enunciado NEUTRO (el prior del vocabulario) ...", flush=True)
    base = puntua(NEUTRO)
    print("[tr]   prior en L24: " + " | ".join(
        conceptos[int(j)] for j in torch.tensor(base[capas[len(capas)//2]]).argsort(descending=True)[:6]))

    casos = []
    for qid in args.qids.split(","):
        if qid not in items:
            print(f"[tr] {qid} no existe, salto")
            continue
        it, v = items[qid], verdad.get(qid, {})
        correcta_txt = str((it.get("options") or {}).get(v.get("correct"), "")).strip(" .")
        prompt = cloze(it.get("stem", ""))
        p = puntua(prompt)

        fila = {"qid": qid, "stem": it.get("stem", ""), "prompt": prompt,
                "correcta_letra": v.get("correct"), "correcta_texto": correcta_txt,
                "pred": v.get("pred_elicit") or v.get("pred"), "ok": bool(v.get("ok")),
                "por_capa": {}}
        # ¿el concepto correcto esta en el vocabulario?
        idx_ok = None
        for i, c in enumerate(conceptos):
            if correcta_txt and c.lower() in correcta_txt.lower():
                idx_ok = i
                break
        fila["concepto_en_vocab"] = conceptos[idx_ok] if idx_ok is not None else None

        print(f"\n[tr] {qid} · correcta='{correcta_txt}' → vocab='{fila['concepto_en_vocab']}'"
              f" · el modelo marcó {fila['pred']} (ok={fila['ok']})")
        for l in list(capas) + ["salida"]:
            d = torch.tensor(p[l]) - torch.tensor(base[l])          # se resta el prior
            orden = d.argsort(descending=True)
            top = [[conceptos[int(j)], round(float(d[j]), 2)] for j in orden[: args.topk]]
            rk = int((d > d[idx_ok]).sum()) + 1 if idx_ok is not None else None
            fila["por_capa"][str(l)] = {"top": top, "rango_correcto": rk}
            et = f"L{l:02d}" if l != "salida" else "SAL"
            print(f"[tr]   {et} " + " · ".join(f"{c}" for c, _ in top[:5]) +
                  (f"    [correcto: rango {rk}]" if rk else ""))
        casos.append(fila)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"neutro": NEUTRO, "conceptos": conceptos, "casos": casos}, fh,
                  indent=1, ensure_ascii=False)
    print(f"\n[tr] -> {args.out}")


if __name__ == "__main__":
    main()
