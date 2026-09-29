import json, os, re, torch, argparse
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--questions", required=True)          # el _v3_formatted.json que corresponda
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--max_new", type=int, default=1024)
ap.add_argument("--out", default="eval_out.jsonl")
ap.add_argument("--strip_think", action="store_true")  # SOLO 70B LatamGPT, NO para los v3
ap.add_argument("--elicit_suffix", default="\n\nRespuesta: (")
ap.add_argument("--decide", choices=["elicit", "text", "prefer_text"], default="elicit",
                help="qué señal usar como pred final (elicit = tu pipeline robusto)")
ap.add_argument("--shard", default="0/1",
                help="i/N: este proceso evalúa solo el trozo i de N (data-parallel). "
                     "Ej: --shard 3/8 procesa la porción 3 de 8.")
args = ap.parse_args()

# --- sharding del dataset (data-parallel: 1 modelo completo por GPU) ---
shard_i, shard_n = (int(x) for x in args.shard.split("/"))
assert 0 <= shard_i < shard_n, f"--shard i/N inválido: {args.shard}"

tok = AutoTokenizer.from_pretrained(args.repo, token=os.environ.get("HF_TOKEN"))
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token

# Con CUDA_VISIBLE_DEVICES=N este proceso ve UNA sola GPU (cuda:0) y carga el
# modelo COMPLETO ahí (un 7-9B cabe en una A100-80GB). NO usamos device_map=auto
# porque eso repartiría 1 modelo entre GPUs; aquí queremos 1 modelo entero por GPU.
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f">>> cargando modelo completo en {dev} (shard {shard_i}/{shard_n})...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    args.repo, dtype=torch.bfloat16,
    token=os.environ.get("HF_TOKEN")).to(dev)
model.eval()

# ---- token(es) de parada: eos nativo + <|im_end|> si existe ----
eos_ids = set()
if tok.eos_token_id is not None:
    eos_ids.add(tok.eos_token_id)
_im = tok.convert_tokens_to_ids("<|im_end|>")
if _im is not None and _im != tok.unk_token_id:
    eos_ids.add(_im)
eos_ids = sorted(eos_ids)
print(">>> eos_ids:", eos_ids, flush=True)


# ---- ids de letra ROBUSTOS: el token real tras el sufijo de elicitación ----
def build_letter_ids(tok, context):
    ctx = tok.encode(context, add_special_tokens=False)
    out = {}
    for l in "abcde":
        ids = set()
        # (1) el token que de verdad sigue al contexto "...Respuesta: ("
        for cand in (l, l.upper()):
            full = tok.encode(context + cand, add_special_tokens=False)
            if len(full) > len(ctx) and full[:len(ctx)] == ctx:
                ids.add(full[len(ctx)])
        # (2) fallbacks (por si el tokenizer fusiona distinto)
        for f in (l, l.upper(), " " + l, " " + l.upper()):
            e = tok.encode(f, add_special_tokens=False)
            if e:
                ids.add(e[0])
        out[l] = sorted(ids)
    return out

LID = build_letter_ids(tok, args.elicit_suffix)
print(">>> letter ids:", {k: v for k, v in LID.items()}, flush=True)


# ---- parser de texto (segunda señal): letra desde ## Final Response ----
def parse_text_letter(gtxt, options):
    seg = gtxt.split("## Final Response", 1)[1] if "## Final Response" in gtxt else gtxt
    low = seg.lower()
    for pat in [
        r'\(([a-e])\)',                                   # (c)
        r'respuesta\s*(?:final|correcta)?\s*:\s*\(?([a-e])\b',  # Respuesta: c
        r'\b([a-e])\)',                                   # c)
        r'alternativa\s*:?\s*\(?([a-e])\b',
        r'opci[oó]n\s*:?\s*\(?([a-e])\b',
        r'letra\s*:?\s*\(?([a-e])\b',
    ]:
        m = re.search(pat, low)
        if m:
            return m.group(1)
    # match del texto de la alternativa contra las opciones: preferir la MÁS LARGA
    # que aparezca (evita que "Amoxicilina" gane sobre "Amoxicilina más ácido...").
    best = None
    for l, txt in (options or {}).items():
        if txt and txt.strip().lower() in low:
            if best is None or len(txt) > len(options[best]):
                best = l
    return best


Q = json.load(open(args.questions))
if args.n:
    Q = Q[:args.n]
# quedarse solo con la porción de este proceso (round-robin -> trozos balanceados)
if shard_n > 1:
    Q = [q for idx, q in enumerate(Q) if idx % shard_n == shard_i]
print(f">>> este shard procesa {len(Q)} preguntas", flush=True)

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
fout = open(args.out, "w", encoding="utf-8")

ok_elic = ok_text = agree = n = 0
for k, q in enumerate(Q):
    p = q["prompt"]
    if args.strip_think:
        p = p.rsplit("## Thinking", 1)[0]

    inp = tok(p, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        g = model.generate(**inp, max_new_tokens=args.max_new, do_sample=False,
                            eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
    gen_ids = g[0][inp["input_ids"].shape[1]:]
    finished = bool(len(gen_ids) and gen_ids[-1].item() in eos_ids)
    gtxt = tok.decode(gen_ids, skip_special_tokens=True)

    # --- elicitación ---
    seq = p + gtxt + args.elicit_suffix
    i2 = tok(seq, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        pr = F.softmax(model(**i2).logits[0, -1].float(), dim=-1)
    sc = {l: float(pr[LID[l]].sum()) for l in LID}
    total = sum(sc.values()) or 1.0
    conf = {l: sc[l] / total for l in sc}           # confianza normalizada sobre a-e
    pred_elic = max(sc, key=sc.get)

    # --- parser de texto ---
    pred_text = parse_text_letter(gtxt, q.get("options"))

    # --- decisión final ---
    if args.decide == "text":
        pred = pred_text or pred_elic
    elif args.decide == "prefer_text":
        pred = pred_text if pred_text else pred_elic
    else:  # elicit (por defecto, tu método robusto)
        pred = pred_elic

    corr = str(q["correct_letter"]).lower()
    n += 1
    ok_elic += (pred_elic == corr)
    if pred_text is not None:
        ok_text += (pred_text == corr)
        agree += (pred_text == pred_elic)

    fout.write(json.dumps({
        "qid": q["question_id"],
        "correct": corr,
        "pred": pred,
        "pred_elicit": pred_elic,
        "pred_text": pred_text,
        "ok": (pred == corr),
        "agree_elic_text": (pred_text == pred_elic) if pred_text else None,
        "finished": finished,
        "confidence": round(conf[pred_elic], 4),
        "scores": {l: round(sc[l], 5) for l in sc},
        "response": gtxt,            # <-- respuesta completa del modelo, guardada
    }, ensure_ascii=False) + "\n")

    if k % 20 == 0:
        print(f"  {k+1}/{len(Q)} | acc_elicit={ok_elic/n:.3f} | "
              f"fin={'Y' if finished else 'N'}", flush=True)

fout.close()
print(f"\n=== {args.repo} · shard {shard_i}/{shard_n} ===")
print(f"accuracy (elicit) [shard] = {ok_elic}/{n} = {ok_elic/n if n else 0:.4f}")
if ok_text or agree:
    print(f"accuracy (texto)  [shard] = {ok_text}/{n} = {ok_text/n if n else 0:.4f}")
    print(f"acuerdo elic/text [shard] = {agree}/{n} = {agree/n if n else 0:.4f}")
print(f"-> {args.out}", flush=True)