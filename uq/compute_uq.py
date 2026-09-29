#!/usr/bin/env python3
"""
compute_uq.py — UQ y calibración (alineado al repo del paper) con elicitación canónica.
=======================================================================================
Consume:
  <model_dir>/greedy/elicited_shard*.jsonl   (letra elicitada canónica, orden canónico)
  <model_dir>/greedy/*_gen.pkl.gz            (seq_logprobs + sections -> G-NLL)
  <model_dir>/seedNN/elicited_shard*.jsonl   (1 baraja por semilla -> Semantic Entropy)

Métodos:
  - G-NLL (single-pass): incertidumbre = -sum(logprob de la sección final_response) del greedy.
  - Semantic Entropy (sampling): entropía sobre la OPCIÓN CANÓNICA elegida en las semillas.
Métricas (como el repo del paper):
  - AUROC = roc_auc_score(1-acc, incertidumbre)
  - confianza = 1 - normalize(incertidumbre);  ECE (10 bins) y Brier sobre (conf, acc)
Convenciones:
  - accuracy greedy (canónica) y accuracy por voto mayoritario de semillas (sin sesgo de posición)
  - las preguntas sin elicitación se excluyen (no se cuentan como error)

Uso:
  python compute_uq.py --model_dir results_gen/qwen_v1 --out uq_out/qwen_v1.csv
  # desglose por especialidad/tipo si el campo existe en --questions_file:
  python compute_uq.py --model_dir results_gen/qwen_v1 --questions_file data/questions_mcq_qwen_formatted.json \
      --group_by specialty --out uq_out/qwen_v1.csv
"""
import argparse
import glob
import gzip
import json
import math
import os
import pickle
from collections import Counter, defaultdict

import numpy as np

try:
    from sklearn.metrics import roc_auc_score
except Exception:
    def roc_auc_score(y, s):
        y = np.asarray(y, int); s = np.asarray(s, float)
        pos, neg = s[y == 1], s[y == 0]
        if len(pos) == 0 or len(neg) == 0:
            return float("nan")
        order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
        _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
        csum = np.cumsum(cnt); avg = (csum - cnt + csum + 1) / 2.0; ranks = avg[inv]
        return (ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def normalize(u):
    u = np.asarray(u, float); lo, hi = u.min(), u.max()
    return np.zeros_like(u) if hi == lo else (u - lo) / (hi - lo)


def ece(conf, acc, n_bins=10):
    conf = np.asarray(conf, float); acc = np.asarray(acc, float)
    edges = np.linspace(0, 1, n_bins + 1); e = 0.0
    for i in range(n_bins):
        m = (conf >= edges[i]) & (conf < edges[i + 1])
        if m.any():
            e += m.mean() * abs(conf[m].mean() - acc[m].mean())
    return float(e)


def brier(conf, acc):
    return float(np.mean((np.asarray(conf, float) - np.asarray(acc, float)) ** 2))


def load_elicited(d):
    """Combina los elicited_shard*.jsonl de un dir en {qid: record}."""
    out = {}
    for p in glob.glob(os.path.join(d, "elicited_shard*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                out[r["qid"]] = r
    return out


def final_logprobs(pk):
    lp = pk.get("seq_logprobs")
    if lp is None:
        return None
    lp = np.asarray(lp, float)
    secs = pk.get("sections") or []
    if secs and len(secs) >= len(lp):
        mask = np.array([secs[i] == "final_response" for i in range(len(lp))])
        if mask.any():
            return lp[mask]
    return lp


def analysis_block(name, acc, unc):
    acc = np.asarray(acc, float); unc = np.asarray(unc, float)
    if len(acc) < 2 or len(np.unique(acc)) < 2:
        return {}
    auroc = roc_auc_score(1 - acc, unc)
    conf = 1 - normalize(unc)
    return {f"{name}_auroc": round(float(auroc), 4),
            f"{name}_ece": round(ece(conf, acc), 4),
            f"{name}_brier": round(brier(conf, acc), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--questions_file", default=None)
    ap.add_argument("--group_by", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max_seeds", type=int, default=None,
                    help="Usa solo las primeras K semillas (seed00..seed{K-1}). Default: todas "
                         "las que haya. Sirve para comparar a K IGUAL modelos medidos con "
                         "distinto número de semillas: la entropía semántica y acc_majvote "
                         "dependen de K, así que un modelo con K=3 no es comparable con uno "
                         "de K=10 salvo que recalcules el de 10 con --max_seeds 3.")
    args = ap.parse_args()

    qmeta = {}
    if args.questions_file and os.path.exists(args.questions_file):
        with open(args.questions_file, encoding="utf-8") as f:
            qmeta = {q["question_id"]: q for q in json.load(f)}

    greedy_el = load_elicited(os.path.join(args.model_dir, "greedy"))
    greedy_pk = {}
    for p in glob.glob(os.path.join(args.model_dir, "greedy", "*_gen.pkl.gz")):
        try:
            with gzip.open(p, "rb") as fh:
                pk = pickle.load(fh)
            greedy_pk[pk["qid"]] = pk
        except Exception:
            pass

    seed_dirs = sorted(glob.glob(os.path.join(args.model_dir, "seed*")))
    n_all = len(seed_dirs)
    if args.max_seeds is not None:
        seed_dirs = seed_dirs[:args.max_seeds]
    seed_el = [load_elicited(d) for d in seed_dirs]
    extra = f" (de {n_all} disponibles, recortado a K={args.max_seeds})" if args.max_seeds is not None else ""
    print(f"greedy elicitado: {len(greedy_el)} | semillas: {len(seed_el)} dirs{extra}")

    rows = []
    for qid, g in greedy_el.items():
        grp = str(qmeta.get(qid, {}).get(args.group_by, "all")) if args.group_by else "all"
        correct = g["correct_canonical"]
        # greedy (single-pass)
        g_correct = int(g["elicited_canonical"] == correct)
        lp = final_logprobs(greedy_pk.get(qid, {}))
        g_nll = float(-lp.sum()) if lp is not None and len(lp) else None
        # semillas (Semantic Entropy sobre opción canónica)
        votes = [sd[qid]["elicited_canonical"] for sd in seed_el if qid in sd]
        if votes:
            cnt = Counter(votes); k = len(votes)
            maj = cnt.most_common(1)[0][0]
            probs = [c / k for c in cnt.values()]
            sem_entropy = -sum(p * math.log2(p) for p in probs if p > 0)
            maj_correct = int(maj == correct)
        else:
            sem_entropy = None; maj_correct = None
        rows.append(dict(qid=qid, group=grp, correct=correct,
                         g_correct=g_correct, g_nll=g_nll,
                         sem_entropy=sem_entropy, maj_correct=maj_correct,
                         agree_text=g.get("agree_text")))

    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r); groups["__overall__"].append(r)

    report = []
    for gname, rs in groups.items():
        rec = {"group": "overall" if gname == "__overall__" else gname, "n": len(rs)}
        rec["acc_greedy"] = round(float(np.mean([r["g_correct"] for r in rs])), 4)
        mv = [r["maj_correct"] for r in rs if r["maj_correct"] is not None]
        if mv:
            rec["acc_majvote"] = round(float(np.mean(mv)), 4)
        # tasa de acuerdo elicitación vs parser de texto (diagnóstico)
        at = [r["agree_text"] for r in rs if r["agree_text"] is not None]
        if at:
            rec["elic_vs_text"] = round(float(np.mean(at)), 3)
        # G-NLL
        gn = [(r["g_correct"], r["g_nll"]) for r in rs if r["g_nll"] is not None]
        if gn:
            rec.update(analysis_block("GNLL", [a for a, _ in gn], [u for _, u in gn]))
        # Semantic Entropy
        se = [(r["maj_correct"], r["sem_entropy"]) for r in rs
              if r["sem_entropy"] is not None and r["maj_correct"] is not None]
        if se:
            rec.update(analysis_block("SE", [a for a, _ in se], [u for _, u in se]))
        report.append(rec)

    report.sort(key=lambda x: (x["group"] != "overall", x["group"]))
    cols = ["group", "n", "acc_greedy", "acc_majvote", "elic_vs_text",
            "SE_auroc", "SE_ece", "SE_brier", "GNLL_auroc", "GNLL_ece", "GNLL_brier"]
    print("\n" + "  ".join(f"{c:>11}" for c in cols))
    for rec in report:
        print("  ".join(f"{str(rec.get(c, '')):>11}" for c in cols))

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        import csv
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
            for rec in report:
                w.writerow({c: rec.get(c, "") for c in cols})
        print(f"\nCSV -> {args.out}")


if __name__ == "__main__":
    main()
