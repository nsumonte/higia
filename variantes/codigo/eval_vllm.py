#!/usr/bin/env python3
"""
eval_vllm.py — el mismo protocolo de evaluación, con vLLM en vez de HF.
=======================================================================
El arnés HF genera de UNA EN UNA. Para 3 modelos x 6 condiciones x 1229
preguntas con salidas de ~2000 tokens eso son dias. vLLM entrega el lote entero
y hace continuous batching: minutos por condicion.

MISMO PROTOCOLO, NO "PARECIDO"
------------------------------
La decision NO es por texto: es por ELICITACION. Se concatena
`prompt + generacion + "\\n\\nRespuesta: ("` y se lee la distribucion del
siguiente token, restringida a los ids de letra. Es lo que hace inmune la
medicion a la prosa evasiva ("descarto a, b...").

Las dos piezas que TIENEN que coincidir con el arnés HF, o los numeros dejan de
ser comparables con todo lo medido (base 0.8836, full v4 0.7836, etc.):

  1. `build_letter_ids` — identica, copiada literal. Cada letra tiene varios
     ids (el token tras "(", la mayuscula, con y sin espacio) y las
     probabilidades se SUMAN por letra.
  2. `parse_text_letter` — identica, incluido que devuelve None cuando el
     modelo nunca declaro su respuesta final. Esos casos se EXCLUYEN del
     estadistico de texto, no cuentan como error.

En vLLM la elicitacion se hace con `allowed_token_ids` + `logprobs`: se
restringe la distribucion a los ids de letra y se leen sus logprobs. La
renormalizacion sobre el conjunto permitido no cambia el argmax ni la confianza
normalizada sobre a-e, que es lo que el arnés reporta.

LO QUE NO SE PORTA, Y POR QUE NO IMPORTA AQUI
---------------------------------------------
`DetenerEnRepeticion`, el criterio de parada que cortaba el bucle DURANTE la
generacion. Era para los modelos markdown que repetian "## Final Response"
hasta agotar max_new. Los modelos native emiten EOS (finished 0.80-1.00), asi
que el bucle casi no aparece. El truncado POSTERIOR del texto (`truncar_bucle`)
si se aplica, identico, y `hubo_bucle` queda en la salida para vigilarlo.

CALIBRACION OBLIGATORIA
-----------------------
Antes de usarlo para nada nuevo, reproducir un numero conocido:

    python3 tools/eval_vllm.py --repo Qwen/Qwen3.5-9B \\
        --questions prompts/preguntas_original_formatted.json \\
        --out /tmp/calib.jsonl --max_new 4096
    # debe dar acc(elicit) ~= 0.8836

Si no calza, NO se usa: todas las comparaciones del proyecto salen del arnés HF.

Uso:
  python3 tools/eval_vllm.py --repo <modelo> --questions <prompts.json> \\
      --out <salida.jsonl> [--max_new 4096] [--n 0]
"""
import argparse
import json
import math
import os
import re

# ------------------------------------------------------------------ marcas
# identicas a las del arnés HF (MARCAS en eval_accuracy_variantes.py)
MARCAS = {
    "markdown": {"final": "## Final Response", "apertura": "## Thinking"},
    "native": {"final": "</think>", "apertura": "<think>"},
}


def truncar_bucle(texto, formato):
    """Copia literal de la del arnés HF."""
    final, apertura = MARCAS[formato]["final"], MARCAS[formato]["apertura"]
    i = texto.find(final)
    if i < 0:
        return texto, False
    resto = texto[i + len(final):]
    cortes = [c for c in (resto.find(m) for m in (final, apertura)) if c >= 0]
    if not cortes:
        return texto, False
    return texto[: i + len(final) + min(cortes)].rstrip(), True


def build_letter_ids(tok, context):
    """COPIA LITERAL del arnés HF. No 'mejorar' esto: cualquier cambio en el
    conjunto de ids cambia la accuracy medida y rompe la comparabilidad."""
    ctx = tok.encode(context, add_special_tokens=False)
    out = {}
    for l in "abcde":
        ids = set()
        for cand in (l, l.upper()):
            full = tok.encode(context + cand, add_special_tokens=False)
            if len(full) > len(ctx) and full[:len(ctx)] == ctx:
                ids.add(full[len(ctx)])
        for f in (l, l.upper(), " " + l, " " + l.upper()):
            e = tok.encode(f, add_special_tokens=False)
            if e:
                ids.add(e[0])
        out[l] = sorted(ids)
    return out


def parse_text_letter(gtxt, options, formato):
    """COPIA LITERAL del arnés HF (con el parche del corte de bucle)."""
    final = MARCAS[formato]["final"]
    if final not in gtxt:
        return None
    seg = gtxt.split(final, 1)[1]
    low = seg.lower()
    for pat in [
        r'\(([a-e])\)',
        r'respuesta\s*(?:final|correcta)?\s*:\s*\(?([a-e])\b',
        r'\b([a-e])\)',
        r'alternativa\s*:?\s*\(?([a-e])\b',
        r'opci[oó]n\s*:?\s*\(?([a-e])\b',
        r'letra\s*:?\s*\(?([a-e])\b',
    ]:
        m = re.search(pat, low)
        if m:
            return m.group(1)
    best = None
    for l, txt in (options or {}).items():
        if txt and txt.strip().lower() in low:
            if best is None or len(txt) > len(options[best]):
                best = l
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--questions", nargs="+", required=True,
                    help="uno o varios ficheros de prompts. El modelo se carga "
                         "UNA vez y se recorren todos: cargar un 9B cuesta ~2 min "
                         "y hacerlo 6 veces por modelo es tiempo tirado.")
    ap.add_argument("--out", nargs="+", required=True,
                    help="una salida por fichero de --questions, en el mismo orden")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--max_new", type=int, default=4096)
    ap.add_argument("--response_format", choices=["markdown", "native"], default="native")
    ap.add_argument("--elicit_suffix", default="\n\nRespuesta: (")
    ap.add_argument("--max_num_seqs", type=int, default=128)
    ap.add_argument("--gpu_util", type=float, default=0.85)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--shard", default="0/1",
                    help="i/N: este proceso evalua solo el trozo i de N "
                         "(round-robin, como el arnes HF). Un modelo completo "
                         "por GPU, data-parallel.")
    args = ap.parse_args()

    FORMATO = args.response_format
    if len(args.out) != len(args.questions):
        raise SystemExit(f"✗ {len(args.questions)} ficheros de preguntas y "
                         f"{len(args.out)} de salida: tienen que ir emparejados.")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.repo, token=os.environ.get("HF_TOKEN"))
    LID = build_letter_ids(tok, args.elicit_suffix)
    print(f">>> letter ids: {LID}", flush=True)
    IDS = sorted({i for v in LID.values() for i in v})

    si, sn = (int(x) for x in args.shard.split("/"))
    if not 0 <= si < sn:
        raise SystemExit(f"✗ --shard invalido: {args.shard}")
    TODOS = []
    for f in args.questions:
        Q = json.load(open(f))
        if args.n:
            Q = Q[:args.n]
        # round-robin, IDENTICO al arnes HF, para que los shards partan el set
        # de la misma forma y los ficheros sean intercambiables
        if sn > 1:
            Q = [q for i, q in enumerate(Q) if i % sn == si]
        TODOS.append(Q)
    largos = [len(tok(q["prompt"], add_special_tokens=False).input_ids)
              for Q in TODOS for q in Q]
    mml = max(largos) + args.max_new + len(tok(args.elicit_suffix).input_ids) + 32
    print(f">>> prompt max={max(largos)} tok -> max_model_len={mml}", flush=True)

    # `max_logprobs` por encima del numero de ids de letra del tokenizer. El
    # default de vLLM es 20 y hay tokenizers que dan mas: BioMistral da 21 y la
    # elicitacion abortaba con VLLMValidationError. El proceso padre no moria,
    # se quedaba en do_wait: 2 h de GPUs a cero sin aviso (2026-09-28).
    llm = LLM(model=args.repo, tensor_parallel_size=args.tp,
              gpu_memory_utilization=args.gpu_util, max_model_len=mml,
              max_num_seqs=args.max_num_seqs,
              max_logprobs=max(20, len(IDS) + 5),
              language_model_only=True, trust_remote_code=True)

    for Q, ruta_q, ruta_out in zip(TODOS, args.questions, args.out):
        print(f"\n>>> {len(Q)} preguntas · {os.path.basename(ruta_q)}", flush=True)
        una_condicion(llm, tok, Q, LID, IDS, FORMATO, ruta_q, ruta_out, args)


def una_condicion(llm, tok, Q, LID, IDS, FORMATO, ruta_q, ruta_out, args):
    from vllm import SamplingParams

    # --- fase 1: generacion (greedy, como el arnés HF con do_sample=False) ---
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new)
    outs = llm.generate([q["prompt"] for q in Q], sp)

    gtxts, finished, bucles = [], [], []
    for o in outs:
        c = o.outputs[0]
        t = c.text
        fin = (c.finish_reason == "stop")
        t, hb = truncar_bucle(t, FORMATO)
        gtxts.append(t)
        finished.append(fin)
        bucles.append(hb)

    # --- fase 2: elicitacion (1 token, distribucion restringida a las letras) ---
    sp2 = SamplingParams(temperature=0.0, max_tokens=1, logprobs=len(IDS),
                         allowed_token_ids=IDS)
    seqs = [q["prompt"] + g + args.elicit_suffix for q, g in zip(Q, gtxts)]
    outs2 = llm.generate(seqs, sp2)

    os.makedirs(os.path.dirname(ruta_out) or ".", exist_ok=True)
    fout = open(ruta_out, "w", encoding="utf-8")
    ok_elic = ok_text = n_text = agree = 0
    for q, g, fin, hb, o2 in zip(Q, gtxts, finished, bucles, outs2):
        lp = o2.outputs[0].logprobs[0]          # {id: Logprob} del 1er token
        sc = {}
        for l, ids in LID.items():
            # se SUMAN las probabilidades de los ids de esa letra, como en HF
            sc[l] = sum(math.exp(lp[i].logprob) for i in ids if i in lp)
        total = sum(sc.values()) or 1.0
        conf = {l: sc[l] / total for l in sc}
        pred_elic = max(sc, key=sc.get)
        pred_text = parse_text_letter(g, q.get("options"), FORMATO)
        corr = str(q["correct_letter"]).lower()

        ok_elic += (pred_elic == corr)
        if pred_text is not None:
            n_text += 1
            ok_text += (pred_text == corr)
            agree += (pred_text == pred_elic)

        marca = MARCAS[FORMATO]["final"]
        pre = g.split(marca, 1)[0] if marca in g else g
        fout.write(json.dumps({
            "qid": q["question_id"],
            "correct": corr,
            "pred": pred_elic,
            "pred_elicit": pred_elic,
            "pred_text": pred_text,
            "ok": (pred_elic == corr),
            "agree_elic_text": (pred_text == pred_elic) if pred_text else None,
            "finished": fin,
            "stop_reason": "eos" if fin else ("bucle" if hb else "max_new"),
            "think_tokens": len(tok(pre, add_special_tokens=False).input_ids),
            "cierre_forzado": False,
            "confidence": round(conf[pred_elic], 4),
            "scores": {l: round(sc[l], 5) for l in sc},
            "response": g,
        }, ensure_ascii=False) + "\n")
    fout.close()

    n = len(Q)
    print(f"=== {args.repo} · {os.path.basename(ruta_q)} ===")
    print(f"accuracy (elicit) = {ok_elic}/{n} = {ok_elic/n:.4f}")
    if n_text:
        print(f"accuracy (texto)  = {ok_text}/{n_text} = {ok_text/n_text:.4f}"
              f"  (imparseables excluidos: {n-n_text})")
        print(f"acuerdo elic/text = {agree/n_text:.4f}")
    print(f"finished          = {sum(finished)/n:.3f}")
    print(f"-> {ruta_out}", flush=True)


if __name__ == "__main__":
    main()
