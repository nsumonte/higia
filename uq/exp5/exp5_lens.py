#!/usr/bin/env python3
"""exp5_lens.py — pkl del logit lens trilingüe, mismo formato que logit_lens_v2.py,
generando con vLLM en vez de `model.generate` de HF.

POR QUÉ NO SE LLAMA A logit_lens_v2.py TAL CUAL
  Genera de a una pregunta con HF: en una GB10 son ~20 h por modelo (1229 × 1024
  tokens a ~15 tok/s). Aquí la generación greedy se hace con vLLM (mismo prompt
  tokenizado con `tokenizer(prompt)`, temperatura 0, max_new 1024, mismo EOS) y
  el logit lens se calcula con un forward teacher-forced sobre prompt+generación
  usando LA MISMA función: logit_lens_v2.compute_logit_lens_per_position. El pkl
  resultante tiene los mismos campos. Lo único que cambia es el motor de la
  generación greedy; por eso el exp. 5 recomputa los 6 checkpoints, GRPO
  incluidos, en vez de mezclar con los pkl del cluster.

FASES (procesos separados para que vLLM suelte la memoria antes de cargar HF)
  gen    vLLM: generación greedy + elicitación 'Respuesta: (' (ids de letra de
         eval_vllm.build_letter_ids) -> gen.jsonl y predictions_greedy.json
  lens   HF: por pregunta, forward con hidden states -> <qid>_gen.pkl.gz
         (versión 'v3.2_trilingual_zh', lid=None como el run con --skip_langid)
         + matriz capa×letra en la posición del veredicto (veredicto.npz) para
         las métricas corregidas de fijación/cambio de veredicto.
"""
import argparse, gzip, json, math, os, pickle, sys, time

AQUI = os.path.dirname(os.path.abspath(__file__))
UQ = os.path.dirname(AQUI)
REPO = os.path.dirname(UQ)
sys.path.insert(0, UQ)


def fase_gen(a, Q):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    sys.path.insert(0, os.path.join(REPO, "variantes", "codigo"))
    from eval_vllm import build_letter_ids as letras_arnes
    tok = AutoTokenizer.from_pretrained(a.modelo)
    pids = [tok(q["prompt"]).input_ids for q in Q]          # = tokenizer(prompt) de logit_lens_v2
    suf = "\n\nRespuesta: ("
    LID = letras_arnes(tok, suf)
    IDS = sorted({i for v in LID.values() for i in v})
    mml = max(map(len, pids)) + a.max_new + len(tok(suf, add_special_tokens=False).input_ids) + 32
    llm = LLM(model=a.modelo, gpu_memory_utilization=0.85, max_model_len=mml, max_num_seqs=128,
              max_logprobs=max(20, len(IDS) + 5), language_model_only=True, trust_remote_code=True)
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in pids],
                        SamplingParams(temperature=0.0, max_tokens=a.max_new))
    gens = [list(o.outputs[0].token_ids) for o in outs]
    fins = [o.outputs[0].finish_reason == "stop" for o in outs]
    sufi = tok(suf, add_special_tokens=False).input_ids
    outs2 = llm.generate([TokensPrompt(prompt_token_ids=p + g + sufi) for p, g in zip(pids, gens)],
                         SamplingParams(temperature=0.0, max_tokens=1, logprobs=len(IDS), allowed_token_ids=IDS))
    preds = {}
    with open(os.path.join(a.out, "gen.jsonl"), "w") as fh:
        for q, g, f, o2 in zip(Q, gens, fins, outs2):
            lp = o2.outputs[0].logprobs[0]
            sc = {l: sum(math.exp(lp[i].logprob) for i in ids if i in lp) for l, ids in LID.items()}
            preds[q["question_id"]] = max(sc, key=sc.get)
            fh.write(json.dumps({"qid": q["question_id"], "gen_ids": g, "finished": f,
                                 "pred": preds[q["question_id"]]}) + "\n")
    json.dump(preds, open(os.path.join(a.out, "predictions_greedy.json"), "w"))
    acc = sum(preds[q["question_id"]] == q["correct_letter"] for q in Q) / len(Q)
    print(f">>> gen: {len(Q)} preguntas · acc(elicit)={acc:.4f} · finished={sum(fins)/len(fins):.3f}", flush=True)


def fase_lens(a, Q):
    import numpy as np, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import logit_lens_v2 as LL
    import probe_layerwise as PL
    tok = AutoTokenizer.from_pretrained(a.modelo)
    model = AutoModelForCausalLM.from_pretrained(a.modelo, torch_dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    targets_info = LL.load_targets_as_token_ids(json.load(open(a.targets)), tok, max_subwords=1)
    excl = targets_info["all_es_ids"] | targets_info["all_en_ids"] | targets_info["all_zh_ids"]
    baseline = LL.build_random_baseline_pairs(tokenizer=tok, vocab_size=model.lm_head.weight.shape[0],
                                              n_pairs=200, exclude_ids=excl, seed=0, min_token_chars=2)
    gen = {r["qid"]: r for r in map(json.loads, open(os.path.join(a.out, "gen.jsonl")))}
    preds = json.load(open(os.path.join(a.out, "predictions_greedy.json")))
    gdir = os.path.join(a.out, "greedy"); os.makedirs(gdir, exist_ok=True)
    ver = {}
    t0 = time.time()
    for k, q in enumerate(Q):
        qid = q["question_id"]
        dest = os.path.join(gdir, f"{qid}_gen.pkl.gz")
        g = gen[qid]["gen_ids"]
        if not g:
            continue
        inp = tok(q["prompt"], return_tensors="pt").to(model.device)
        plen = inp["input_ids"].shape[1]
        full = torch.cat([inp["input_ids"][0], torch.tensor(g, device=model.device)]).unsqueeze(0)
        if not os.path.exists(dest):
            res = LL.compute_logit_lens_per_position(model=model, tokenizer=tok, full_input_ids=full,
                                                     prompt_len=plen, targets_info=targets_info,
                                                     baseline_pair_ids=baseline, lid=None, top_k=30)
            with torch.no_grad():   # log-prob por token en la capa final (= scores de generate, greedy)
                lg = model(full).logits[0, plen - 1:-1].float()
                slp = torch.log_softmax(lg, -1).gather(1, torch.tensor(g, device=lg.device)[:, None])[:, 0]
            sections, smeta = LL.detect_sections(g, tok)
            pq = {"qid": qid, "prompt": q["prompt"], "answer_text": q.get("answer_text", ""),
                  "correct_letter": q["correct_letter"],
                  "gen_tokens_str": [LL._decode_no_cleanup(tok, [t]) for t in g], "gen_ids": g,
                  "sections": sections, "section_meta": smeta,
                  "medical_tokens": LL.detect_medical_tokens(g, targets_info),
                  **{c: res[c] for c in ("p_es_target", "p_en_target", "p_zh_target", "pair_score_mean",
                                         "pair_score_frac_es", "zh_score_mean", "zh_en_score_mean",
                                         "baseline_score_mean", "p_es_langid", "p_en_langid", "p_zh_langid",
                                         "entropy", "kl_to_final", "num_layers", "n_pairs", "n_zh_pairs",
                                         "n_zh_en_pairs", "n_baseline", "top_k_sampled")},
                  "gen_len": len(g), "version": "v3.2_trilingual_zh", "seq_logprobs": slp.cpu().numpy(),
                  "temperature": 0.0, "top_p": 1.0, "seed": 0,
                  "motor_generacion": "vllm-0.31.0 greedy", "finished": gen[qid]["finished"]}
            with gzip.open(dest + ".tmp", "wb") as fh:
                pickle.dump(pq, fh, protocol=4)
            os.replace(dest + ".tmp", dest)
            del res
        # ---- matriz capa×letra en la posición natural del veredicto (Sonda 4) ----
        letters = sorted(q["options"]) or list("abcde")
        lid_ = PL.build_letter_ids(tok, letters)
        ck = PL.find_checkpoints(g, lambda ids: LL._decode_no_cleanup(tok, ids), 6, letters)
        iv = ck["verdict_tok"]
        if iv is not None and 0 <= iv < len(g) and plen - 1 + iv < full.shape[1] - 1:
            P, _ = PL.layerwise_letter_matrix(LL, model, full, plen - 1 + iv, lid_, letters)
            ver[qid] = (P, letters, preds.get(qid) or ck["chosen_letter"], q["correct_letter"])
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if k % 50 == 0:
            print(f"  lens {k}/{len(Q)} · {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(os.path.join(a.out, "veredicto.npz"),
                        qids=np.array(list(ver)), P=np.array([v[0] for v in ver.values()], dtype=object),
                        letters=np.array(["".join(v[1]) for v in ver.values()]),
                        chosen=np.array([v[2] or "" for v in ver.values()]),
                        correct=np.array([v[3] for v in ver.values()]))
    n = len([f for f in os.listdir(gdir) if f.endswith("_gen.pkl.gz")])
    print(f">>> lens: {n} pkl · veredicto en {len(ver)} preguntas · {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fase", choices=["gen", "lens"])
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--n", type=int, default=0, help="dry-run: primeras N preguntas")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    Q = json.load(open(a.questions))
    if a.n:
        Q = Q[:a.n]
    {"gen": fase_gen, "lens": fase_lens}[a.fase](a, Q)
