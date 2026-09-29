#!/usr/bin/env python
import json, argparse, statistics as st, glob, os

def load_scores(nll_dir):
    scores = {}
    for p in glob.glob(os.path.join(nll_dir, "nll_shard_*_of_*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if "error" not in r:
                    scores[r["idx"]] = r
    return scores

def pct(xs, q):
    xs = sorted(xs); k = (len(xs)-1)*q
    lo = int(k); hi = min(lo+1, len(xs)-1)
    return xs[lo] + (xs[hi]-xs[lo])*(k-lo)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--nll_dir", required=True)
    ap.add_argument("--metric", default="nll_final_only",
                    choices=["nll_final_only", "nll_full"])
    ap.add_argument("--drop_top_frac", type=float, default=0.0)
    ap.add_argument("--drop_bottom_frac", type=float, default=0.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--report_only", action="store_true")
    args = ap.parse_args()

    with open(args.data_path, encoding="utf-8") as f:
        data = [d for d in json.load(f) if d.get("Pregunta") and d.get("Respuesta")]
    scores = load_scores(args.nll_dir)
    print(f"Ejemplos: {len(data)} | con score: {len(scores)}")
    if not scores:
        print("!! No se cargaron scores. Revisa --nll_dir y que los .jsonl no esten vacios.")
        return

    vals = [(idx, s[args.metric]) for idx, s in scores.items() if s.get(args.metric) is not None]
    xs = [v for _, v in vals]
    print(f"\nDistribucion de {args.metric} (mean NLL por token):")
    for q in (0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99):
        print(f"  p{int(q*100):>2} = {pct(xs, q):.3f}")
    print(f"  media={st.mean(xs):.3f}  min={min(xs):.3f}  max={max(xs):.3f}")

    by_bloom = {}
    for idx, s in scores.items():
        if s.get(args.metric) is not None:
            by_bloom.setdefault(s.get("bloom", ""), []).append(s[args.metric])
    print("\nNLL medio por taxonomia_bloom:")
    for b, v in sorted(by_bloom.items(), key=lambda kv: -st.mean(kv[1])):
        print(f"  {b or 'SIN_ETIQUETA':14s} n={len(v):>7,}  media={st.mean(v):.3f}")

    if args.report_only:
        return

    vals.sort(key=lambda t: t[1])
    n = len(vals)
    lo_cut = int(n * args.drop_bottom_frac)
    hi_cut = n - int(n * args.drop_top_frac)
    keep_idx = {idx for idx, _ in vals[lo_cut:hi_cut]}
    keep = [d for i, d in enumerate(data) if i in keep_idx or i not in scores]
    print(f"\nDescartados top {args.drop_top_frac:.0%} + bottom {args.drop_bottom_frac:.0%}"
          f"  ->  conservados {len(keep)} / {len(data)}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(keep, f, ensure_ascii=False)
        print(f"Escrito: {args.out}")

if __name__ == "__main__":
    main()
