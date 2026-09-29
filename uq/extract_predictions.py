#!/usr/bin/env python3
"""
extract_predictions.py — la letra elegida la da el MODELO, no un regex.
=======================================================================
Forward-only (NO regenera): toma el prompt + los gen_ids YA guardados en cada
*_gen.pkl.gz, añade un sufijo neutro ("\\n\\nRespuesta: (") y lee el argmax de la
distribución del siguiente token restringida a los IDs de letra. Inmune a prosa,
hedging y "descarto a, b...". Canónica la elección vía 'perm' del questions_file.

Pensado para correr MIENTRAS el modelo sigue cargado (antes de borrarlo), shardeado
1 dir por GPU como la generación. Reusa los gen_ids -> es barato (un forward por
pregunta, sin muestrear).

Salida: <out_file> (.jsonl), una línea por pregunta:
  {qid, elicited_surface, elicited_canonical, letter_probs,
   text_letter, agree_text, correct_canonical}

Uso (greedy, orden canónico):
  CUDA_VISIBLE_DEVICES=0 python extract_predictions.py \
    --hf_repo nsumonte/higia-qwen3.5-9b-medical-es \
    --pkl_dir results_gen/qwen_v1/greedy \
    --questions_file data/questions_mcq_qwen_formatted.json \
    --out_file results_gen/qwen_v1/greedy/elicited_shard0.jsonl \
    --start_idx 0 --end_idx 200 --shard_id 0
Uso (semilla, barajada):  --questions_file data/variants/qwen/questions_seed00.json
"""
import argparse
import glob
import gzip
import json
import os
import pickle
import re

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# parser de texto SOLO para auditoría (no decide la etiqueta)
_LET = re.compile(r"(?<![A-Za-z])\(?([a-eA-E])\)")


def text_letter(text, letters):
    cands = [m.group(1).lower() for m in _LET.finditer(text) if m.group(1).lower() in set(letters)]
    return cands[-1] if cands else None


def build_letter_ids(tok, letters):
    out = {l: set() for l in letters}
    for l in letters:
        for f in (l, l.upper(), " " + l, " " + l.upper(), "(" + l, "(" + l.upper()):
            ids = tok.encode(f, add_special_tokens=False)
            if ids:
                out[l].add(ids[0])
    return {l: sorted(s) for l, s in out.items()}


def process_job(model, tok, dev, suffix_ids, letter_ids_cache, batch_size,
                pkl_dir, questions_file, out_file, start_idx, end_idx, shard_id):
    with open(questions_file, encoding="utf-8") as f:
        qmap = {q["question_id"]: q for q in json.load(f)}

    pkls = sorted(glob.glob(os.path.join(pkl_dir, "*_gen.pkl.gz")))
    s = start_idx or 0
    e = end_idx if end_idx is not None else len(pkls)
    pkls = pkls[s:e]

    def elicit_batch(rows):
        """rows: lista de (qid, seq_ids, letters). Devuelve dict qid->(surface, probs)."""
        maxlen = max(len(r[1]) for r in rows)
        pad = tok.pad_token_id
        input_ids, attn = [], []
        for _, seq, _ in rows:                       # left-pad
            padlen = maxlen - len(seq)
            input_ids.append([pad] * padlen + seq)
            attn.append([0] * padlen + [1] * len(seq))
        input_ids = torch.tensor(input_ids, device=dev)
        attn = torch.tensor(attn, device=dev)
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attn).logits[:, -1, :].float()
        probs = F.softmax(logits, dim=-1)
        res = {}
        for bi, (qid, _, letters) in enumerate(rows):
            key = tuple(letters)
            if key not in letter_ids_cache:
                letter_ids_cache[key] = build_letter_ids(tok, letters)
            lids = letter_ids_cache[key]
            scores = {l: float(probs[bi, lids[l]].sum()) if lids[l] else 0.0 for l in letters}
            surface = max(scores, key=scores.get)
            res[qid] = (surface, {l: round(v, 5) for l, v in scores.items()})
        return res

    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
    out = open(out_file, "w", encoding="utf-8")
    batch, n = [], 0
    for pth in pkls:
        try:
            with gzip.open(pth, "rb") as fh:
                pk = pickle.load(fh)
        except Exception:
            continue
        qid = pk.get("qid")
        q = qmap.get(qid, {})
        letters = sorted((q.get("options") or {}).keys()) or list("abcde")
        prompt_ids = tok(pk["prompt"], return_tensors="pt")["input_ids"][0].tolist()
        seq = prompt_ids + list(pk["gen_ids"]) + suffix_ids
        batch.append((qid, seq, letters, q, pk))
        if len(batch) >= batch_size:
            n += _flush(batch, elicit_batch, out)
            batch = []
    if batch:
        n += _flush(batch, elicit_batch, out)
    out.close()
    print(f"[shard {shard_id}] {n} -> {out_file}")


def _flush(batch, elicit_batch, out):
    rows = [(b[0], b[1], b[2]) for b in batch]
    res = elicit_batch(rows)
    for qid, seq, letters, q, pk in batch:
        surface, scores = res[qid]
        perm = q.get("perm") or {}
        canonical = perm.get(surface, surface)
        correct_canonical = str(q.get("orig_correct_letter")
                                 or q.get("correct_letter")
                                 or pk.get("correct_letter") or "").strip().lower()
        tl = text_letter("".join(pk.get("gen_tokens_str") or []), letters)
        out.write(json.dumps({
            "qid": qid,
            "elicited_surface": surface,
            "elicited_canonical": canonical,
            "letter_probs": scores,
            "text_letter": tl,
            "agree_text": (tl == surface),
            "correct_canonical": correct_canonical,
        }, ensure_ascii=False) + "\n")
    return len(batch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_repo", required=True)
    ap.add_argument("--suffix", default="\n\nRespuesta: (")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    # modo lote: un JSON con varios jobs -> el modelo se carga UNA sola vez
    ap.add_argument("--jobs_file", default=None,
                    help="JSON: [{pkl_dir, questions_file, out_file, start_idx, end_idx}]")
    # modo single (un solo dir)
    ap.add_argument("--pkl_dir")
    ap.add_argument("--questions_file")
    ap.add_argument("--out_file")
    ap.add_argument("--start_idx", type=int, default=None)
    ap.add_argument("--end_idx", type=int, default=None)
    ap.add_argument("--shard_id", type=str, default="")
    args = ap.parse_args()

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.hf_repo, token=hf_token)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.hf_repo, torch_dtype=dtype, device_map={"": 0}, token=hf_token)
    model.eval()
    dev = model.device
    suffix_ids = tok.encode(args.suffix, add_special_tokens=False)
    letter_ids_cache = {}

    if args.jobs_file:
        with open(args.jobs_file, encoding="utf-8") as f:
            jobs = json.load(f)
    else:
        jobs = [dict(pkl_dir=args.pkl_dir, questions_file=args.questions_file,
                     out_file=args.out_file, start_idx=args.start_idx,
                     end_idx=args.end_idx)]
    for j in jobs:
        process_job(model, tok, dev, suffix_ids, letter_ids_cache, args.batch_size,
                    j["pkl_dir"], j["questions_file"], j["out_file"],
                    j.get("start_idx"), j.get("end_idx"), args.shard_id)


if __name__ == "__main__":
    main()
