#!/usr/bin/env python3
"""
gen_variantes_local.py — genera las variantes LLM EN LOCAL, por lotes, en las 8 GPUs.
=====================================================================================
POR QUE SE SACA DE OPENROUTER
Dos razones, y la de calidad pesa mas que la de velocidad:

1. CALIDAD. Los generadores baratos de la API producen counterfactuals que el
   panel ciego rechaza: medido, 44 % de aceptacion con `llama-3.3-70b` sobre
   items normales y ~8 % sobre el pool filtrado. `Qwen3.8-27B` esta en cache
   local y saca **0.9015 en EUNACOM contra 0.8804 del base** (PRESUPUESTO §14,
   McNemar p=0.0042), cierra el canal el 99.8 % de las veces y fue el profesor
   del que se destilo v9. Es mejor generador medico en español que cualquiera
   de los baratos, y no cuesta nada.

2. VELOCIDAD. Por API es una llamada con latencia por item; en local vLLM
   genera miles en un solo lote. Con 8 A100 ociosas, pagar latencia de red era
   tirar el cluster.

QUE HACE Y QUE NO
Genera y CACHEA los candidatos; NO los valida. La validacion por consenso
ciego sigue en OpenRouter a proposito: un panel que corriera en el mismo
cluster y con modelos de la misma familia que el generador dejaria de ser una
segunda opinion independiente. La independencia del panel es la razon de que
exista.

Salida: /data/grpo/variantes_generadas.jsonl, que `build_grpo_pool.py` lee con
--variantes_local en vez de llamar al generador.

Uso:
  python3 grpo/gen_variantes_local.py --dificultad /data/grpo/dificultad_control.jsonl
  python3 grpo/gen_variantes_local.py --n_paraphrase 2000 --n_counterfactual 5000
"""
import argparse
import json
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
import build_grpo_pool as B     # noqa: E402


def main():
    ap = argparse.ArgumentParser(
        description="Genera variantes LLM en local con vLLM (8 GPUs).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Uso:")[-1])
    ap.add_argument("--modelo", default="Qwen/Qwen3.8-27B",
                    help="generador local (default: %(default)s)")
    ap.add_argument("--salida", default="/data/grpo/variantes_generadas.jsonl")
    ap.add_argument("--dificultad", default="/data/grpo/dificultad_control.jsonl",
                    help="para preferir items que el modelo de partida ya domina")
    ap.add_argument("--max_conf", type=float, default=0.90)
    ap.add_argument("--n_paraphrase", type=int, default=2200)
    ap.add_argument("--n_counterfactual", type=int, default=5000)
    ap.add_argument("--tp", type=int, default=4, help="tensor parallel")
    ap.add_argument("--gpu_util", type=float, default=0.90)
    ap.add_argument("--max_tokens", type=int, default=1400)
    ap.add_argument("--semilla", type=int, default=1234)
    ap.add_argument("--openrouter_frac", type=float, default=0.25,
                    help="fraccion de candidatos que genera OpenRouter en vez "
                         "del modelo local. NO es por velocidad —el local es mas "
                         "rapido y mejor— sino por VARIABILIDAD: un unico "
                         "generador imprime su estilo en las 7000 variantes, y "
                         "el modelo aprenderia ese estilo tanto como la tarea. "
                         "(default: %(default)s)")
    ap.add_argument("--modelos_openrouter", nargs="+",
                    default=["meta-llama/llama-3.3-70b-instruct",
                             "deepseek/deepseek-chat-v3.1",
                             "google/gemini-2.5-flash"],
                    help="se rotan por item (default: %(default)s)")
    ap.add_argument("--hilos_or", type=int, default=16)
    args = ap.parse_args()

    if args.n_paraphrase < 0 or args.n_counterfactual < 0:
        raise SystemExit("✗ cantidades negativas")
    if not 0 < args.gpu_util <= 1:
        raise SystemExit(f"✗ --gpu_util fuera de (0,1]: {args.gpu_util}")

    os.environ.setdefault("HF_HOME", "/data/hf_cache")

    # ---- fuentes limpias, mismo camino que el pool -------------------------
    items = B.cargar_fuentes()
    arnes_h, arnes_s = B.cargar_arnes()
    items, _ = B.filtrar_contaminados(items, arnes_h, arnes_s, usar_jaccard=False)

    # ---- marcar cuales domina el modelo de partida -------------------------
    # Las variantes LLM salen PREFERENTEMENTE de esos: un counterfactual sobre
    # un item que los modelos ya no saben responder no se puede validar, y
    # ademas no prueba nada. Romper un item que el modelo acierta con los ojos
    # cerrados es justo la prueba de si razona sobre el caso.
    import math
    dif = {}
    if os.path.exists(args.dificultad):
        for ln in open(args.dificultad, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                lp = r.get("logprobs") or {}
                if lp:
                    t = max(lp, key=lp.get)
                    dif[r["id"]] = (t, math.exp(lp[t]))
    n_triv = 0
    for it in items:
        pid = B.rid(it["src_id"], "mcq", "original", it["stem"],
                    json.dumps(it["options"], sort_keys=True, ensure_ascii=False),
                    it["correct"])
        d = dif.get(pid)
        it["_trivial"] = bool(d and d[0] == it["correct"] and d[1] >= args.max_conf)
        n_triv += it["_trivial"]
    print(f">>> {n_triv}/{len(items)} items los domina el checkpoint de partida")

    apto = lambda it: (4 <= len(it["options"]) <= 5
                       and not any(B.es_nota(v) for v in it["options"].values()))
    faciles = [it for it in items if apto(it) and it["_trivial"]]
    resto = [it for it in items if apto(it) and not it["_trivial"]]
    import random
    random.Random(args.semilla).shuffle(faciles)
    random.Random(args.semilla + 1).shuffle(resto)

    def toma(n, usados):
        out = []
        for it in faciles + resto:
            if len(out) >= n:
                break
            if it["src_id"] in usados:
                continue
            usados.add(it["src_id"])
            out.append(it)
        return out

    u_p, u_c = set(), set()
    lote = ([("paraphrase", it) for it in toma(args.n_paraphrase, u_p)]
            + [("counterfactual", it) for it in toma(args.n_counterfactual, u_c)])
    if not lote:
        raise SystemExit("✗ no hay candidatos")

    hechos = set()
    if os.path.exists(args.salida):
        for ln in open(args.salida, encoding="utf-8"):
            try:
                r = json.loads(ln)
                hechos.add((r["tipo"], r["src_id"]))
            except Exception:
                pass
        print(f">>> reanudando: {len(hechos)} ya generadas")
    lote = [(t, it) for t, it in lote if (t, it["src_id"]) not in hechos]
    print(f">>> a generar: {len(lote)} candidatos "
          f"({sum(1 for t,_ in lote if t=='paraphrase')} paraphrase, "
          f"{sum(1 for t,_ in lote if t=='counterfactual')} counterfactual)")
    if not lote:
        print("  ✓ nada que hacer")
        return

    # ---- prompts ------------------------------------------------------------
    def prompt(tipo, it):
        opts = B.bloque_opciones(it["options"])
        ej = ", ".join(f'"{l}": "..."' for l in sorted(it["options"])[:3]) + ", ..."
        if tipo == "paraphrase":
            cuerpo = B.P_PARAPHRASE.format(stem=it["stem"], opts=opts)
        else:
            cuerpo = B.P_COUNTERFACTUAL.format(stem=it["stem"], opts=opts,
                                               correct=it["correct"])
        # render nativo de Qwen, sin apply_chat_template (convencion del repo)
        return (f"<|im_start|>user\n{cuerpo}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n")

    # --- reparto local / OpenRouter ----------------------------------------
    import random as _r
    rr = _r.Random(args.semilla + 99)
    lote_or, lote_loc = [], []
    for par in lote:
        (lote_or if rr.random() < args.openrouter_frac else lote_loc).append(par)
    print(f">>> reparto: {len(lote_loc)} local ({args.modelo}) · "
          f"{len(lote_or)} OpenRouter ({len(args.modelos_openrouter)} modelos)")

    fh = open(args.salida, "a", encoding="utf-8")
    n_ok = n_mal = 0

    def registra(tipo, it, d, generador):
        """Valida la forma y escribe. Devuelve True si el candidato sirve."""
        nonlocal n_ok, n_mal
        reg = {"tipo": tipo, "src_id": it["src_id"], "generador": generador}
        if not d:
            reg["estado"] = "malformada"; n_mal += 1
        elif tipo == "paraphrase":
            opts = {str(k).lower(): str(v).strip()
                    for k, v in (d.get("options") or {}).items()}
            if (set(opts) != set(it["options"]) or any(not v for v in opts.values())
                    or all(B.norm(opts[k]) == B.norm(it["options"][k]) for k in opts)):
                reg["estado"] = "malformada"; n_mal += 1
            else:
                reg.update(estado="ok", options=opts, correct=it["correct"],
                           stem=it["stem"]); n_ok += 1
        else:
            nstem = str(d.get("stem", "")).strip()
            ncorr = str(d.get("correct", "")).strip().lower()[:1]
            if (len(nstem) < 40 or ncorr not in it["options"]
                    or ncorr == it["correct"] or B.norm(nstem) == B.norm(it["stem"])
                    or B.hstem(nstem) in arnes_h):
                reg["estado"] = "malformada"; n_mal += 1
            else:
                reg.update(estado="ok", stem=nstem, options=it["options"],
                           correct=ncorr,
                           variable_modificada=d.get("variable_modificada"),
                           justificacion=d.get("justificacion"),
                           correct_original=it["correct"]); n_ok += 1
        fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
        return reg.get("estado") == "ok"

    # --- OpenRouter primero, en hilos, mientras no hay GPU ocupada ----------
    if lote_or and os.environ.get("OPENROUTER_API_KEY", "").strip():
        import concurrent.futures as cf
        orq = B.OpenRouter("/data/grpo/variantes_or.llmcache.jsonl", intervalo=0.08)

        def _una_or(k_par):
            k, (tipo, it) = k_par
            m = args.modelos_openrouter[k % len(args.modelos_openrouter)]
            opts = B.bloque_opciones(it["options"])
            cuerpo = (B.P_PARAPHRASE.format(stem=it["stem"], opts=opts)
                      if tipo == "paraphrase"
                      else B.P_COUNTERFACTUAL.format(stem=it["stem"], opts=opts,
                                                     correct=it["correct"]))
            return tipo, it, B.extraer_json(orq.chat(m, cuerpo, max_tokens=1500)), m

        print(f">>> generando {len(lote_or)} por OpenRouter...", flush=True)
        with cf.ThreadPoolExecutor(args.hilos_or) as ex:
            for j, (tipo, it, d, m) in enumerate(
                    ex.map(_una_or, list(enumerate(lote_or)))):
                registra(tipo, it, d, m)
                if (j + 1) % 500 == 0:
                    print(f"    {j+1}/{len(lote_or)} · ok {n_ok}", flush=True)
        fh.flush()
        print(f"    OpenRouter: ok {n_ok} · malformadas {n_mal}")
    elif lote_or:
        print("  ⚠ sin OPENROUTER_API_KEY: todo se genera en local")
        lote_loc += lote_or
        lote_or = []

    lote = lote_loc
    prompts = [prompt(t, it) for t, it in lote]
    if not prompts:
        fh.close()
        print(f"\n  ✓ {n_ok} utiles · {n_mal} malformados -> {args.salida}")
        return

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.modelo)
    largos = [len(tok(p, add_special_tokens=False).input_ids) for p in prompts]
    mml = max(largos) + args.max_tokens + 64
    print(f">>> prompt max={max(largos)} -> max_model_len={mml}")
    print(f">>> cargando {args.modelo} (tp={args.tp})", flush=True)

    llm = LLM(model=args.modelo, tensor_parallel_size=args.tp,
              gpu_memory_utilization=args.gpu_util, max_model_len=mml,
              trust_remote_code=True, language_model_only=True)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    outs = llm.generate(prompts, sp)

    for (tipo, it), o in zip(lote, outs):
        registra(tipo, it, B.extraer_json(o.outputs[0].text), args.modelo)
    fh.flush()
    os.fsync(fh.fileno())
    fh.close()

    print(f"\n  ✓ {n_ok} candidatos utiles · {n_mal} malformados -> {args.salida}")
    print(f"    (el consenso ciego sigue en OpenRouter: un panel local y de la")
    print(f"     misma familia que el generador no seria una segunda opinion)")


if __name__ == "__main__":
    main()
