#!/usr/bin/env python3
"""exp5_preparar.py — insumos FIJOS del experimento 5 (se corre una vez, en el preflight).

1. Preguntas. Se reconstruyen de los pkl greedy publicados de los GRPO
   (nsumonte/higia-uq-hidden-states@4e829c3, post_grpo/{qwen,llama}_grpo.tar):
   mismo `prompt` byte a byte, mismo qid y correct_letter que la tanda que dio
   74,1/92,0. `control` (pre_grpo/qwen_init.tar) tiene exactamente los mismos
   prompts que qwen_grpo (1229/1229). Cada base reusa el prompt de su familia
   (convención de run_queue_bases.sh). Las letras de `options` se leen del prompt.

2. Targets trilingües. El `targets_trilingual.json` original (cluster,
   /home/nvidia/higia/shared/data/prompts/) NO está publicado en ningún repo.
   Se reconstruye como la UNIÓN de los términos que aparecen etiquetados en
   `medical_tokens` en los seis conjuntos de pkl publicados (qwen_base,
   qwen_init, qwen_grpo, llama_base, llama_v2, llama_grpo). Cada etiqueta sale
   de un par aceptado por load_targets_as_token_ids, así que es un SUBCONJUNTO
   EXACTO de la lista original. Una sola lista de términos para ambas familias;
   cada tokenizer aplica luego el filtro max_subwords=1 término a término.
   Como load_targets_as_token_ids exige pares (es, en) y filtra el par entero,
   se emparejan términos YA filtrados (zip por orden alfabético, ciclando la
   lista más corta): las métricas por conjunto (p_es/p_en/p_zh_target, las que
   usa este experimento) no dependen del emparejamiento; las métricas PAREADAS
   (pair_score_*) quedan sin significado y no se usan.

Salidas en <out>/: questions_{qwen,llama}.json, targets_{qwen,llama}.json,
terminos_union.json y preparar.json (conteos y sha256).
"""
import argparse, glob, gzip, hashlib, itertools, json, os, pickle, re

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True, help="dir con <modelo>/greedy/*.pkl.gz publicados")
ap.add_argument("--viejos", required=True, help="dir con qwen_base, llama_base, llama_v2 (higia-uq-*)")
ap.add_argument("--tok_qwen", required=True)
ap.add_argument("--tok_llama", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def pkls(d):
    for f in sorted(glob.glob(os.path.join(d, "*_gen.pkl.gz"))):
        yield pickle.load(gzip.open(f))


def sha(f):
    return hashlib.sha256(open(f, "rb").read()).hexdigest()


resumen = {}
# ---------- 1. preguntas ----------
for fam, src in (("qwen", "qwen_grpo"), ("llama", "llama_grpo")):
    Q = []
    for p in pkls(os.path.join(a.ref, src, "greedy")):
        letras = re.findall(r"^([a-e])\) ", p["prompt"].split("Alternativas:")[-1], flags=re.M)
        assert letras and letras == sorted(letras), p["qid"]
        Q.append({"question_id": p["qid"], "prompt": p["prompt"], "correct_letter": p["correct_letter"],
                  "answer_text": p.get("answer_text", ""), "options": {l: "" for l in letras}})
    Q.sort(key=lambda q: q["question_id"])
    assert len(Q) == 1229 and len({q["question_id"] for q in Q}) == 1229, (fam, len(Q))
    f = os.path.join(a.out, f"questions_{fam}.json")
    json.dump(Q, open(f, "w"), ensure_ascii=False, indent=0)
    resumen[f"questions_{fam}"] = {"n": len(Q), "sha256": sha(f), "fuente": f"{src}/greedy"}

# control = mismos prompts que qwen_grpo (se verifica, no se asume)
pq = {q["question_id"]: q["prompt"] for q in json.load(open(os.path.join(a.out, "questions_qwen.json")))}
dif = sum(pq.get(p["qid"]) != p["prompt"] for p in pkls(os.path.join(a.ref, "qwen_init", "greedy")))
assert dif == 0, f"control tiene {dif} prompts distintos a qwen_grpo"
resumen["control_prompts_distintos"] = dif

# ---------- 2. targets ----------
fuentes = [os.path.join(a.ref, m, "greedy") for m in ("qwen_grpo", "qwen_init", "llama_grpo")] + \
          [os.path.join(a.viejos, m, "greedy") for m in ("qwen_base", "llama_base", "llama_v2")]
terms = {"es": set(), "en": set(), "zh": set()}
for d in fuentes:
    for p in pkls(d):
        for m in p.get("medical_tokens") or []:
            if m:
                l, t = m.split(":", 1)
                if t and t != "?":
                    terms[l].add(t)
union = {k: sorted(v) for k, v in terms.items()}
json.dump(union, open(os.path.join(a.out, "terminos_union.json"), "w"), ensure_ascii=False, indent=0)
resumen["terminos_union"] = {k: len(v) for k, v in union.items()}

from transformers import AutoTokenizer
for fam, tp in (("qwen", a.tok_qwen), ("llama", a.tok_llama)):
    tok = AutoTokenizer.from_pretrained(tp)
    uno = lambda w: len(tok.encode(" " + w, add_special_tokens=False)) == 1
    es = [t for t in union["es"] if uno(t)]
    en = [t for t in union["en"] if uno(t)]
    zh = union["zh"]
    n = max(len(es), len(en))
    pares = [{"es": e, "en": g, "zh": [zh[i % len(zh)]] if zh else []}
             for i, (e, g) in enumerate(zip(itertools.islice(itertools.cycle(es), n),
                                             itertools.islice(itertools.cycle(en), n)))]
    f = os.path.join(a.out, f"targets_{fam}.json")
    json.dump(pares, open(f, "w"), ensure_ascii=False, indent=0)
    resumen[f"targets_{fam}"] = {"pares": len(pares), "es_1subword": len(es), "en_1subword": len(en),
                                 "zh": len(zh), "sha256": sha(f)}

json.dump(resumen, open(os.path.join(a.out, "preparar.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(resumen, indent=1, ensure_ascii=False))
