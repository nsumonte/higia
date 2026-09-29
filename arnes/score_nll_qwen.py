#!/usr/bin/env python
"""
score_nll_qwen.py — puntúa cada ejemplo del corpus por perplejidad (NLL) bajo Qwen BASE.

Análogo a MaybeKnown para texto libre: en vez de "¿acierta?" medimos "¿qué tan
esperable le resulta la respuesta al base?". NLL alto = 'Unknown'-like (candidato a
descartar: enseña a fabricar y causa forgetting en un base fuerte). NLL medio/bajo =
el base ya lo modela bien.

Reutiliza EXACTAMENTE el render de entrenamiento (jinja directo sobre el chat_template
del tokenizer, SIN apply_chat_template -> no reinyecta <think>) y el masking de labels
del SFT_stage1_v3.py. Una sola pasada forward por ejemplo (sin muestreo).

Saca dos números por ejemplo (mean NLL por token, length-normalized):
  - nll_full        : sobre toda la completion entrenada (## Thinking + ## Final Response)
                      -> análogo directo a la loss de SFT.
  - nll_final_only  : sobre SOLO la Respuesta final (sin CoT), rendida como respuesta
                      del assistant -> análogo a "¿conoce la conclusión?".

Uso (un proceso por GPU, igual que eval_parallel.sh):
    CUDA_VISIBLE_DEVICES=0 python score_nll_qwen.py \
        --model_path /data/hf_cache/.../Qwen3.5-9B \
        --data_path  /data/higia_qwen_v3/data/merged_medical_datasets_v2.json \
        --out_dir    /data/higia_qwen_v3/data/nll_scores \
        --shard 0/8 --max_seq_len 2048
"""
import os, json, argparse, math
import torch
from jinja2 import Template
from transformers import AutoModelForCausalLM, AutoTokenizer

def build_completion(da):
    """Mismo cuerpo que Train_dataset.get_response."""
    if da.get("Razonamiento_Complejo"):
        return "## Thinking\n\n{}\n\n## Final Response\n\n{}".format(
            da["Razonamiento_Complejo"], da["Respuesta"])
    return da["Respuesta"]

def render(template, tok, q, a):
    """Render idéntico al de entrenamiento (jinja directo, add_generation_prompt)."""
    full = template.render(
        messages=[{"role": "user", "content": q}, {"role": "assistant", "content": a}],
        bos_token=tok.bos_token, eos_token=tok.eos_token, add_generation_prompt=False)
    query = template.render(
        messages=[{"role": "user", "content": q}],
        bos_token=tok.bos_token, eos_token=tok.eos_token, add_generation_prompt=True)
    full_ids = tok.encode(full, add_special_tokens=False)
    query_ids = tok.encode(query, add_special_tokens=False)
    return full_ids, len(query_ids)

@torch.no_grad()
def mean_nll(model, tok, full_ids, n_query, max_seq_len, device):
    """NLL medio (por token) sobre los tokens de completion, con el mismo truncado
    que el entrenamiento (preserva pregunta + cola de la respuesta)."""
    if len(full_ids) > max_seq_len:
        budget = max_seq_len - n_query
        if budget <= 0:
            full_ids = full_ids[:max_seq_len]; n_query = min(n_query, max_seq_len)
        else:
            full_ids = full_ids[:n_query] + full_ids[n_query:][-budget:]
    if len(full_ids) <= n_query:      # nada que puntuar
        return None, 0
    ids = torch.tensor([full_ids], device=device)
    logits = model(ids, use_cache=False).logits[0]          # [T, V]
    # loss en posición t predice token t+1; tokens de completion = [n_query, T)
    logp = torch.log_softmax(logits[:-1].float(), dim=-1)
    tgt = ids[0, 1:]
    tok_logp = logp.gather(1, tgt.unsqueeze(1)).squeeze(1)   # [T-1]
    comp = tok_logp[n_query-1:]                              # completion targets
    n = comp.numel()
    return (-comp.mean().item(), n) if n > 0 else (None, 0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard", default="0/1")       # i/N
    ap.add_argument("--max_seq_len", type=int, default=2048)
    args = ap.parse_args()

    i, N = map(int, args.shard.split("/"))
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"nll_shard_{i}_of_{N}.jsonl")

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    assert tok.chat_template, "El tokenizer no trae chat_template (ChatML de Qwen)."
    template = Template(tok.chat_template)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, trust_remote_code=True).cuda().eval()
    device = model.device

    with open(args.data_path, encoding="utf-8") as f:
        data = json.load(f)
    data = [d for d in data if d.get("Pregunta") and d.get("Respuesta")]
    my = [(idx, d) for idx, d in enumerate(data) if idx % N == i]
    print(f"[shard {i}/{N}] {len(my)} de {len(data)} ejemplos -> {out_path}", flush=True)

    done = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for idx, da in my:
            q = da["Pregunta"]
            rec = {"idx": idx, "has_cot": bool(da.get("Razonamiento_Complejo")),
                   "bloom": (da.get("taxonomia_bloom") or "").strip().upper()}
            try:
                full_ids, nq = render(template, tok, q, build_completion(da))
                nll_full, n_full = mean_nll(model, tok, full_ids, nq, args.max_seq_len, device)
                fin_ids, nqf = render(template, tok, q, da["Respuesta"])   # solo respuesta final
                nll_fin, n_fin = mean_nll(model, tok, fin_ids, nqf, args.max_seq_len, device)
                rec.update(nll_full=nll_full, n_full=n_full,
                           nll_final_only=nll_fin, n_final=n_fin)
            except Exception as e:
                rec["error"] = str(e)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done += 1
            if done % 2000 == 0:
                out.flush(); print(f"[shard {i}/{N}] {done}/{len(my)}", flush=True)
    print(f"[shard {i}/{N}] listo: {done} ejemplos", flush=True)

if __name__ == "__main__":
    main()