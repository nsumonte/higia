#!/usr/bin/env python3
"""t5_lens.py — re-clasificación del logit lens trilingüe del exp. 5 con targets v2, SIN re-generar.

QUÉ SE REUTILIZA Y QUÉ NO
  Se reutiliza la generación del exp. 5 (gen.jsonl: vLLM greedy, max_new 1024). NO se pueden reutilizar
  las proyecciones: los pkl del exp. 5 guardan solo la masa YA sumada sobre los ids de cada bucket
  (p_es_target, …), no la distribución sobre el vocabulario. Hay que repetir el forward teacher-forced.

UNA PASADA, TRES CONJUNTOS DE BUCKETS
  Por pregunta: un forward con hidden states y, por capa, la misma proyección que
  logit_lens_v2.compute_logit_lens_per_position (final_norm → lm_head → softmax, sobre las posiciones
  que predicen cada token generado). Sobre esas probabilidades se suman tres conjuntos de buckets:
    v2      targets_v2_<fam>.json: solo ids que son palabra completa (construir_targets_v2.py)
    viejo1  targets reconstruidos del exp. 5, solo el id de la forma principal de cada término
            (sin los trozos que agrega la expansión de variantes)
    viejo   targets reconstruidos del exp. 5 con logit_lens_v2.load_targets_as_token_ids tal cual
            (= exp. 5; sirve de CONTROL: debe reproducir su tri_all)
  Para cada conjunto, las posiciones «médicas» son las de logit_lens_v2.detect_medical_tokens con ese
  conjunto (igual que la Sonda 3 de probe_layerwise.py), y se acumula la suma por capa de P(es), P(en),
  P(zh) en esas posiciones → tri_all = suma / n_posiciones, en la grilla de 41 capas normalizadas
  (interpolación lineal, igual que probe_layerwise.agg_curves; con capas idénticas dentro de un
  modelo, media de interpolaciones = interpolación de la media).
  Además, para el chequeo de sanidad: masa acumulada POR ID en cada bucket y banda (v2 y viejo).

SALIDA  <out>/t5_acum.npz (acumuladores) + <out>/t5_por_pregunta.jsonl (n posiciones por conjunto) + .fin
"""
import argparse, json, os, sys, time
from collections import defaultdict

AQUI = os.path.dirname(os.path.abspath(__file__))
UQ = os.path.dirname(AQUI)
sys.path.insert(0, UQ)
LANGS = ("es", "en", "zh")
BANDAS = ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))


def ti_v2(path):
    T = json.load(open(path))
    pairs, S = [], {k: set() for k in LANGS}
    for c in T["targets"]:
        pairs.append({"es": c["es"], "en": c["en"], "zh_terms": c["zh"], "es_all_ids": c["es_ids"],
                      "en_all_ids": c["en_ids"], "zh_all_ids": c["zh_ids"]})
        for k in LANGS:
            S[k] |= set(c[f"{k}_ids"])
    return {"pairs": pairs, **{f"all_{k}_ids": S[k] for k in LANGS}}


def ti_viejo1(ti_viejo):
    """Mismos pares que el exp. 5, pero cada bucket solo con el id de la forma principal."""
    pairs, S = [], {k: set() for k in LANGS}
    for p in ti_viejo["pairs"]:
        q = {"es": p["es"], "en": p["en"], "zh_terms": p["zh_terms"], "es_all_ids": [p["es_first_id"]],
             "en_all_ids": [p["en_first_id"]], "zh_all_ids": sorted(set(p["zh_first_ids"]))}
        pairs.append(q)
        for k in LANGS:
            S[k] |= set(q[f"{k}_all_ids"])
    return {"pairs": pairs, **{f"all_{k}_ids": S[k] for k in LANGS}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--targets_v2", required=True)
    ap.add_argument("--targets_viejo", required=True, help="insumos/targets_<fam>.json del exp. 5")
    ap.add_argument("--gen_dir", required=True, help="dir con gen.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="piloto: primeras N preguntas")
    a = ap.parse_args()
    import numpy as np, torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import logit_lens_v2 as LL
    tok = AutoTokenizer.from_pretrained(a.modelo)
    viejo = LL.load_targets_as_token_ids(json.load(open(a.targets_viejo)), tok, max_subwords=1)
    TI = {"v2": ti_v2(a.targets_v2), "viejo1": ti_viejo1(viejo), "viejo": viejo}
    for nom, ti in TI.items():
        print(f"  {nom}: " + " ".join(f"|{k}|={len(ti[f'all_{k}_ids'])}" for k in LANGS), flush=True)
    model = AutoModelForCausalLM.from_pretrained(a.modelo, torch_dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    norm, head = LL._get_final_norm(model), model.lm_head
    dev = head.weight.device
    IDX = {nom: {k: torch.tensor(sorted(ti[f"all_{k}_ids"]), dtype=torch.long, device=dev) for k in LANGS}
           for nom, ti in TI.items()}
    Q = json.load(open(a.questions))
    Q = Q[:a.n] if a.n else Q
    gen = {r["qid"]: r for r in map(json.loads, open(os.path.join(a.gen_dir, "gen.jsonl")))}
    os.makedirs(a.out, exist_ok=True)
    NL = None
    suma = {}                       # (conj, lang) -> [NL] suma de P sobre posiciones médicas
    npos = defaultdict(int)         # conj -> n posiciones médicas
    porid = {}                      # (conj, lang, banda) -> [len(ids)] masa por id en posiciones médicas
    porid_n = defaultdict(int)
    fh = open(os.path.join(a.out, "t5_por_pregunta.jsonl"), "w")
    t0 = time.time()
    for k, q in enumerate(Q):
        g = gen[q["question_id"]]["gen_ids"]
        if not g:
            continue
        inp = tok(q["prompt"], return_tensors="pt").to(dev)
        plen = inp["input_ids"].shape[1]
        full = torch.cat([inp["input_ids"][0], torch.tensor(g, device=dev)]).unsqueeze(0)
        pos = {nom: [i for i, m in enumerate(LL.detect_medical_tokens(g, ti)) if m] for nom, ti in TI.items()}
        rec = {"qid": q["question_id"], "gen_len": len(g), **{f"n_{nom}": len(p) for nom, p in pos.items()}}
        with torch.no_grad():
            hs = model(full, output_hidden_states=True).hidden_states
            if NL is None:
                NL = len(hs)
                for nom in TI:
                    for lg in LANGS:
                        suma[(nom, lg)] = np.zeros(NL)
                        for b in range(4):
                            porid[(nom, lg, b)] = np.zeros(len(IDX[nom][lg]))
            pos_t = {nom: torch.tensor(p, dtype=torch.long, device=dev) for nom, p in pos.items() if p}
            for L in range(NL):
                b = min(3, int(4 * L / (NL - 1)))
                h = hs[L][0, plen - 1:full.shape[1] - 1].to(dev)       # slice del lens: predice cada token generado
                pr = F.softmax(head(norm(h).to(head.weight.dtype)).float(), dim=-1)
                for nom, pt in pos_t.items():
                    sub = pr.index_select(0, pt)
                    for lg in LANGS:
                        ix = IDX[nom][lg]
                        if ix.numel() == 0:
                            continue
                        P = sub.index_select(1, ix)
                        suma[(nom, lg)][L] += float(P.sum(1).sum())
                        if nom in ("v2", "viejo"):
                            porid[(nom, lg, b)] += P.sum(0).double().cpu().numpy()
                del pr
            del hs
        for nom, p in pos.items():
            npos[nom] += len(p)
        for b in range(4):
            porid_n[b] += 1
        fh.write(json.dumps(rec) + "\n")
        torch.cuda.empty_cache()
        if k % 50 == 0:
            print(f"  t5 {k}/{len(Q)} · {time.time()-t0:.0f}s · posiciones {dict(npos)}", flush=True)
    fh.close()
    np.savez_compressed(os.path.join(a.out, "t5_acum.npz"), NL=NL, n_preguntas=len(Q),
                        **{f"suma__{nom}__{lg}": v for (nom, lg), v in suma.items()},
                        **{f"npos__{nom}": n for nom, n in npos.items()},
                        **{f"porid__{nom}__{lg}__{b}": v for (nom, lg, b), v in porid.items()},
                        **{f"ids__{nom}__{lg}": IDX[nom][lg].cpu().numpy() for nom in TI for lg in LANGS})
    print(f">>> t5: {len(Q)} preguntas · NL={NL} · posiciones {dict(npos)} · {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
