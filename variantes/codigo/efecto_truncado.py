#!/usr/bin/env python3
"""
efecto_truncado.py — mide si el bucle de generación contamina la elicitación.
============================================================================
Los modelos de SFT parcial (top20/top25) muchas veces no emiten EOS y entran
en bucle repitiendo el bloque "## Final Response" hasta agotar `max_new`.
Eso importa porque `eval_accuracy.py` construye la elicitación así:

    seq = prompt + generacion_completa + "\\n\\nRespuesta: ("

o sea que la logit de la letra se lee condicionada al bucle entero, cortado
en el punto arbitrario donde cayó `max_new`. Si la letra predicha cambia al
truncar la generación en el primer bloque de respuesta, entonces la accuracy
medida depende de `max_new` y no solo de la competencia del modelo, y
comparar un modelo que cicla contra uno que termina queda confundido.

Este script recalcula la elicitación de dos formas sobre las MISMAS
generaciones ya guardadas —sin volver a generar— y compara:

  (a) tal cual la hace el harness: prompt + generación completa
  (b) con la generación truncada al final del primer bloque de respuesta

El formato objetivo del entrenamiento es
"## Thinking\\n\\n{cot}\\n\\n## Final Response\\n\\n{answer}", así que todo lo
que venga después de un segundo "## Final Response" o "## Thinking" es basura
del bucle.

Uso:
  python3 tools/efecto_truncado.py \
      --resultados eval_out/sub120_top25__original.jsonl \
      --prompts prompts/preguntas_original_formatted.json \
      --repo /data/higia_train/ckpts/higia_qwen3.5_9b_v4_top25_1ep/checkpoint-0-3732/tfmr
"""
import argparse
import collections
import glob
import json
import os

MARCAS = ("## Final Response", "## Thinking")


def truncar(texto):
    """Corta al final del primer bloque de respuesta.

    Devuelve (texto_truncado, n_bloques_removidos). Si no hay ningún
    "## Final Response" la generación se quedó a medio razonar y no hay nada
    que cortar.
    """
    i = texto.find("## Final Response")
    if i < 0:
        return texto, 0
    resto = texto[i + len("## Final Response"):]
    cortes = [resto.find(m) for m in MARCAS]
    cortes = [c for c in cortes if c >= 0]
    if not cortes:
        return texto, 0
    j = min(cortes)
    removidos = sum(resto[j:].count(m) for m in MARCAS)
    return texto[: i + len("## Final Response") + j].rstrip(), removidos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultados", required=True,
                    help="jsonl de eval_accuracy.py, o un glob de shards")
    ap.add_argument("--prompts", required=True, help="el *_formatted.json usado")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--elicit_suffix", default="\n\nRespuesta: (")
    ap.add_argument("--limite", type=int, default=0, help="0 = todas")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rutas_res = sorted(glob.glob(args.resultados)) or [args.resultados]
    filas = []
    for r in rutas_res:
        with open(r) as fh:
            filas += [json.loads(l) for l in fh if l.strip()]
    if args.limite:
        filas = filas[: args.limite]

    prompts = {q["question_id"]: q["prompt"] for q in json.load(open(args.prompts))}
    filas = [f for f in filas if f["qid"] in prompts]
    print(f">>> {len(filas)} respuestas a reevaluar (sin regenerar)")

    tok = AutoTokenizer.from_pretrained(args.repo, token=os.environ.get("HF_TOKEN"))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f">>> cargando el modelo en {dev} (solo forward, no genera)")
    model = AutoModelForCausalLM.from_pretrained(
        args.repo, dtype=torch.bfloat16, token=os.environ.get("HF_TOKEN")).to(dev)
    model.eval()

    # ids de letra robustos: el token real que sigue al sufijo de elicitación
    def letra_ids(ctx):
        base = tok.encode(ctx, add_special_tokens=False)
        out = {}
        for l in "abcde":
            ids = set()
            for cand in (l, l.upper()):
                full = tok.encode(ctx + cand, add_special_tokens=False)
                if len(full) > len(base) and full[: len(base)] == base:
                    ids.add(full[len(base)])
            out[l] = sorted(ids) or [tok.encode(l, add_special_tokens=False)[0]]
        return out

    LID = letra_ids(args.elicit_suffix)

    def elicitar(seq):
        i = tok(seq, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            pr = F.softmax(model(**i).logits[0, -1].float(), dim=-1)
        sc = {l: float(sum(pr[t] for t in LID[l])) for l in LID}
        return max(sc, key=sc.get)

    tabla = collections.Counter()
    cambios = []
    n_trunc = 0
    for k, f in enumerate(filas):
        p = prompts[f["qid"]]
        completo = f["response"]
        cortado, removidos = truncar(completo)
        if removidos:
            n_trunc += 1

        pred_a = elicitar(p + completo + args.elicit_suffix)
        pred_b = elicitar(p + cortado + args.elicit_suffix)
        corr = f["correct"]
        tabla[(pred_a == corr, pred_b == corr)] += 1
        if pred_a != pred_b:
            cambios.append((f["qid"], pred_a, pred_b, corr, removidos))
        if (k + 1) % 20 == 0:
            print(f"  {k+1}/{len(filas)}", flush=True)

    n = len(filas)
    acc_a = sum(v for kk, v in tabla.items() if kk[0]) / n
    acc_b = sum(v for kk, v in tabla.items() if kk[1]) / n
    print(f"\n{'=' * 70}")
    print(f"respuestas                          : {n}")
    print(f"con bucle que se pudo truncar       : {n_trunc}  ({n_trunc/n:.1%})")
    print(f"la letra predicha CAMBIÓ al truncar : {len(cambios)}  ({len(cambios)/n:.1%})")
    print()
    print(f"accuracy con la generación completa : {acc_a:.4f}   <- lo que mide hoy el harness")
    print(f"accuracy con la generación truncada : {acc_b:.4f}")
    print(f"delta                               : {acc_b - acc_a:+.4f}")
    print()
    print(f"  acierta en ambas          : {tabla[(True, True)]}")
    print(f"  solo con completa         : {tabla[(True, False)]}")
    print(f"  solo con truncada         : {tabla[(False, True)]}")
    print(f"  falla en ambas            : {tabla[(False, False)]}")
    if cambios:
        print(f"\nprimeros cambios (qid, completa -> truncada, correcta, bloques removidos):")
        for c in cambios[:15]:
            marca = "  <-- se arregla" if c[2] == c[3] else ("  <-- se rompe" if c[1] == c[3] else "")
            print(f"  {c[0]:32s} {c[1]} -> {c[2]}   (correcta {c[3]}, {c[4]} bloques){marca}")


if __name__ == "__main__":
    main()
