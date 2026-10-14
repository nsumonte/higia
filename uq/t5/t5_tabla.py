#!/usr/bin/env python3
"""t5_tabla.py — tabla de T5 (y piloto/chequeo) desde los t5_acum.npz de t5_lens.py.

tri_all(conjunto) = suma de P(bucket) en las posiciones médicas de ese conjunto / n posiciones, por capa,
interpolado a la grilla de 41 capas normalizadas (como probe_layerwise) y promediado por banda (como
exp5_tabla.banda: la banda 0.75–1.00 incluye la salida).
CONTROL: el conjunto «viejo» debe reproducir el tri_all del exp. 5 (probe_arrays.npz) — si no, el
cálculo propio no es el del arnés y la tabla no vale.
CHEQUEO DE FRECUENCIA: en cada bucket y banda, fracción de la masa del bucket que se lleva cada id;
falla si alguno pasa del 1 %.
Uso: t5_tabla.py --raiz ~/higia_runs/t5/out --modelos base control ... [--exp5 ~/higia_runs/exp5/out] [--md salida.md]
"""
import argparse, json, os
import numpy as np

GRID = np.linspace(0, 1, 41)
BANDAS = ((0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))
LANGS = ("es", "en", "zh")
CONJ = ("v2", "viejo1", "viejo")


def banda(v, lo, hi):
    sel = (GRID >= lo) & ((GRID < hi) if hi < 1 else (GRID <= hi))
    return float(np.nanmean(np.asarray(v)[sel]))


def curvas(z):
    NL = int(z["NL"]); out = {}
    for c in CONJ:
        n = int(z[f"npos__{c}"]) if f"npos__{c}" in z.files else 0
        out[c] = {lg: (np.interp(GRID, np.linspace(0, 1, NL), z[f"suma__{c}__{lg}"] / n) if n and len(z[f"ids__{c}__{lg}"])
                       else np.full(len(GRID), np.nan)) for lg in LANGS}
        out[c]["npos"] = n
    return out


def referencia(exp5, raiz, m, n):
    """tri_all del exp. 5 sobre LAS MISMAS preguntas: desde sus pkl (p_*_target en las posiciones de
    medical_tokens, como trilingual_from_pkl) si están; si no, el probe_arrays.npz completo."""
    import gzip, pickle
    gd = os.path.join(exp5, m, "greedy")
    qids = [json.loads(l)["qid"] for l in open(os.path.join(raiz, m, "t5_por_pregunta.jsonl"))]
    if os.path.isdir(gd):
        S = {lg: None for lg in LANGS}; N = 0
        for q in qids:
            pk = pickle.load(gzip.open(os.path.join(gd, f"{q}_gen.pkl.gz")))
            pos = [i for i, t in enumerate(pk["medical_tokens"]) if t]
            if not pos:
                continue
            N += len(pos)
            for lg in LANGS:
                v = np.asarray(pk[f"p_{lg}_target"])[pos, :].sum(0)
                S[lg] = v if S[lg] is None else S[lg] + v
        NL = len(S["es"])
        return {lg: np.interp(GRID, np.linspace(0, 1, NL), S[lg] / N) for lg in LANGS}
    e = np.load(os.path.join(exp5, m, "probe_out", m, "probe_arrays.npz"), allow_pickle=True)
    return {lg: e[f"tri_all_{lg}"] for lg in LANGS}


def frecuencia(z, tok=None):
    filas = []
    for c in ("v2", "viejo"):
        for lg in LANGS:
            ids = z[f"ids__{c}__{lg}"]
            for b in range(4):
                v = z[f"porid__{c}__{lg}__{b}"]
                if not len(v) or v.sum() <= 0:
                    continue
                f = v / v.sum(); o = np.argsort(-f)
                filas.append({"conj": c, "lang": lg, "banda": b, "max": float(f[o[0]]), "id_max": int(ids[o[0]]),
                              "n_sobre_1pct": int((f > 0.01).sum()), "n_ids": int(len(ids)),
                              "top5": [(int(ids[i]), float(f[i])) for i in o[:5]]})
    return filas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", required=True)
    ap.add_argument("--modelos", nargs="+", required=True)
    ap.add_argument("--exp5", default=os.path.expanduser("~/higia_runs/exp5/out"))
    ap.add_argument("--tok", nargs="*", default=[], help="modelo=dir_tokenizer para decodificar ids del chequeo")
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    toks = {}
    if a.tok:
        from transformers import AutoTokenizer
        toks = {k: AutoTokenizer.from_pretrained(v) for k, v in (x.split("=", 1) for x in a.tok)}
    pct = lambda x: "--" if x != x else f"{100 * x:.1f}"
    L, R = [], {}
    L += ["### Control: el conjunto «viejo» recalculado vs tri_all del exp. 5 (máx |Δ| en la grilla, ×100)", "",
          "| checkpoint | n preguntas | posiciones viejo | es | en | zh |", "|---|---:|---:|---:|---:|---:|"]
    for m in a.modelos:
        z = np.load(os.path.join(a.raiz, m, "t5_acum.npz"), allow_pickle=True)
        C = curvas(z); R[m] = {"C": C, "z": z}
        e = referencia(a.exp5, a.raiz, m, int(z["n_preguntas"]))
        d = [np.nanmax(np.abs(C["viejo"][lg] - e[lg])) for lg in LANGS]
        R[m]["ctrl"] = d
        L.append(f"| `{m}` | {int(z['n_preguntas'])} | {C['viejo']['npos']} | " + " | ".join(f"{100 * x:.3f}" for x in d) + " |")
    L += ["", "(Referencia: los pkl del exp. 5 de las mismas preguntas; si no están en este nodo, su probe_arrays.npz de 1229.)", "",
          "### Masa por banda (es / en / zh, ×100) con cada conjunto de targets", "",
          "| checkpoint | targets | posiciones | " + " | ".join(f"capas {lo:.2f}–{hi:.2f}" for lo, hi in BANDAS) + " | salida |",
          "|---|---|---:|" + "---:|" * (len(BANDAS) + 1)]
    for m in a.modelos:
        C = R[m]["C"]
        for c in CONJ:
            L.append(f"| `{m}` | {c} | {C[c]['npos']} | " + " | ".join(" / ".join(pct(banda(C[c][lg], lo, hi)) for lg in LANGS) for lo, hi in BANDAS)
                     + " | " + " / ".join(pct(C[c][lg][-1]) for lg in LANGS) + " |")
    L += ["", "### Reparto relativo en la banda 0.75–1.00: es / en / zh sobre (es+en+zh)", "",
          "| checkpoint | v2 | viejo1 | viejo |", "|---|---|---|---|"]
    for m in a.modelos:
        C = R[m]["C"]; cel = []
        for c in CONJ:
            v = [banda(C[c][lg], 0.75, 1.0) for lg in LANGS]; v = [0 if x != x else x for x in v]; t = sum(v) or 1
            cel.append(" / ".join(f"{100 * x / t:.1f} %" for x in v))
        L.append(f"| `{m}` | " + " | ".join(cel) + " |")
    L += ["", "### Chequeo de frecuencia (fracción máxima de la masa de un bucket que se lleva un solo id)", "",
          "| checkpoint | targets | bucket | " + " | ".join(f"banda {i}" for i in range(4)) + " | ids > 1 % (peor banda) | id dominante (peor banda) |",
          "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for m in a.modelos:
        F = frecuencia(R[m]["z"]); R[m]["frec"] = F
        tok = toks.get(m)
        for c in ("v2", "viejo"):
            for lg in LANGS:
                fs = [f for f in F if f["conj"] == c and f["lang"] == lg]
                if not fs:
                    continue
                by = {f["banda"]: f for f in fs}; peor = max(fs, key=lambda f: f["max"])
                nom = repr(tok.decode([peor["id_max"]])) if tok else str(peor["id_max"])
                L.append(f"| `{m}` | {c} | {lg} ({peor['n_ids']} ids) | " + " | ".join(
                    f"{100 * by[b]['max']:.1f} %" if b in by else "--" for b in range(4))
                    + f" | {peor['n_sobre_1pct']} | {nom} {100 * peor['max']:.1f} % |")
    L += ["", "### Robustez: reparto es / en / zh en la banda alta (capas del último cuarto, desde la masa por id), "
          "completo y sin el id dominante de cada bucket", "",
          "| checkpoint | targets | completo | sin top-1 | sin top-3 |", "|---|---|---|---|---|"]
    for m in a.modelos:
        z = R[m]["z"]
        for c in ("v2", "viejo"):
            cel = []
            for k in (0, 1, 3):
                v = []
                for lg in LANGS:
                    p = z[f"porid__{c}__{lg}__3"]
                    v.append(float(np.sort(p)[::-1][k:].sum()) if len(p) else 0.0)
                t = sum(v) or 1
                cel.append(" / ".join(f"{100 * x / t:.1f} %" for x in v))
            L.append(f"| `{m}` | {c} | " + " | ".join(cel) + " |")
    txt = "\n".join(L) + "\n"
    if a.md:
        open(a.md, "w").write(txt)
    json.dump({m: {"ctrl_max_abs": R[m]["ctrl"],
                   "bandas": {c: {f"{lo:.2f}-{hi:.2f}": {lg: banda(R[m]["C"][c][lg], lo, hi) for lg in LANGS} for lo, hi in BANDAS} for c in CONJ},
                   "salida": {c: {lg: float(R[m]["C"][c][lg][-1]) for lg in LANGS} for c in CONJ},
                   "curva": {c: {lg: R[m]["C"][c][lg].tolist() for lg in LANGS} for c in CONJ},
                   "npos": {c: R[m]["C"][c]["npos"] for c in CONJ}, "frecuencia": R[m]["frec"]}
               for m in a.modelos}, open((a.md or os.path.join(a.raiz, "t5_tabla.md")).replace(".md", ".json"), "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()
