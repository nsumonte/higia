#!/usr/bin/env python3
"""exp5_tabla.py — tabla y borrador de bitácora del experimento 5 (sin interpretar).

Por checkpoint:
  · logit lens trilingüe en tokens médicos generados (Sonda 3 de probe_layerwise,
    `tri_all_*` sobre la grilla de 41 capas normalizadas): masa media en el
    conjunto es / en / otro(zh) por banda de profundidad, y su reparto relativo.
  · idioma de superficie por diccionario (n_med_* de per_question.csv): es la
    cifra que la tanda publicada reportó como «74,1 % / 92,0 %».
  · veredicto (posición natural de la letra, Sonda 4):
      legado   % con verdict_flip_layer (solo definible si elegida != correcta)
      fijación mediana de la 1ª capa desde la que el argmax de letra no cambia
      cambio   % con argmax de letra no constante entre capas con masa >= 0.1
  · accuracy por elicitación y fracción que termina antes de max_new.
Control de cambio de protocolo: GRPO recomputados vs probe_arrays.npz publicados.
"""
import argparse, csv, json, os
import numpy as np
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--out_dir", required=True)
ap.add_argument("--dest", required=True)
ap.add_argument("--ref", default=os.path.expanduser("~/higia_runs/exp5/hf_ref/probe_out"))
a = ap.parse_args()
C = yaml.safe_load(open(a.config))
BANDAS = C["protocolo"]["bandas_profundidad"]
GRID = np.linspace(0, 1, 41)
MASA_MIN = 0.1
IDS = [m["id"] for m in C["modelos"]]


def banda(v, lo, hi):
    sel = (GRID >= lo) & ((GRID < hi) if hi < 1 else (GRID <= hi))
    return float(np.nanmean(np.asarray(v)[sel]))


def veredicto(f):
    z = np.load(f, allow_pickle=True)
    fij, cambio, n = [], 0, len(z["qids"])
    for P in z["P"]:
        P = np.asarray(P, dtype=float)
        am = P.argmax(1); fin = am[-1]
        l = len(am) - 1
        while l > 0 and am[l - 1] == fin:
            l -= 1
        fij.append(l / (len(am) - 1))
        con = am[P.sum(1) >= MASA_MIN]
        cambio += len(set(con.tolist())) > 1
    return {"n": n, "fij_p50": float(np.median(fij)) if fij else float("nan"),
            "cambio": cambio / n if n else float("nan")}


R = {}
for m in IDS:
    d = os.path.join(a.out_dir, m)
    z = np.load(os.path.join(d, "probe_out", m, "probe_arrays.npz"))
    rows = list(csv.DictReader(open(os.path.join(d, "probe_out", m, "per_question.csv"))))
    gen = [json.loads(l) for l in open(os.path.join(d, "gen.jsonl"))]
    Q = {q["question_id"]: q["correct_letter"] for q in json.load(open(os.path.join(
        os.path.expanduser(C["insumos"]["dir"]), f"questions_{[x for x in C['modelos'] if x['id'] == m][0]['familia']}.json")))}
    med = {k: sum(int(r[f"n_med_{k}"] or 0) for r in rows) for k in ("es", "en", "zh")}
    tot = sum(med.values()) or 1
    R[m] = {
        "acc": sum(g["pred"] == Q[g["qid"]] for g in gen) / len(gen),
        "fin": sum(g["finished"] for g in gen) / len(gen),
        "bandas": {f"{lo:.2f}-{hi:.2f}": {k: banda(z[f"tri_all_{k}"], lo, hi) for k in ("es", "en", "zh")}
                   for lo, hi in BANDAS},
        "salida": {k: float(z[f"tri_all_{k}"][-1]) for k in ("es", "en", "zh")},
        "curva": {k: z[f"tri_all_{k}"].tolist() for k in ("es", "en", "zh")},
        "superficie": {k: med[k] / tot for k in med},
        "flip_legado": sum(r["verdict_flip_layer"] not in ("", "nan") for r in rows) / len(rows),
        "error": sum(r["is_correct"] != "True" for r in rows) / len(rows),
        **veredicto(os.path.join(d, "veredicto.npz")),
    }

# ---------------- tabla ----------------
pct = lambda x: f"{100 * x:.1f}"
L = ["## Experimento 5 — logit lens trilingüe en 6 checkpoints (EUNACOM original, 1229)", "",
     "Protocolo fijado en `uq/exp5/exp5_config.yaml` (recomputados los 6 con el mismo pipeline). "
     "Masa = probabilidad media que el logit lens asigna al conjunto de primeros subwords de los términos "
     "médicos de cada idioma, en las posiciones de tokens médicos generados (Sonda 3, `tri_all_*`). "
     "«otro» = zh del probe trilingüe.", "",
     "### Masa por banda de profundidad (es / en / otro), ×100", "",
     "| checkpoint | acc | termina | " + " | ".join(f"capas {k}" for k in R[IDS[0]]["bandas"]) + " | salida |",
     "|---|---:|---:|" + "---:|" * (len(BANDAS) + 1)]
for m in IDS:
    r = R[m]
    L.append(f"| `{m}` | {r['acc']:.4f} | {r['fin']:.3f} | "
             + " | ".join(" / ".join(pct(r["bandas"][b][k]) for k in ("es", "en", "zh")) for b in r["bandas"])
             + " | " + " / ".join(pct(r["salida"][k]) for k in ("es", "en", "zh")) + " |")
L += ["", "### Reparto relativo en la banda más profunda antes de la salida (0.75–1.00): en / (es+en+otro)", "",
      "| checkpoint | es | en | otro | idioma de superficie (diccionario, n_med_*) es / en / otro |",
      "|---|---:|---:|---:|---:|"]
for m in IDS:
    b = R[m]["bandas"]["0.75-1.00"]; t = sum(b.values()) or 1
    s = R[m]["superficie"]
    L.append(f"| `{m}` | {pct(b['es'] / t)} % | {pct(b['en'] / t)} % | {pct(b['zh'] / t)} % | "
             f"{pct(s['es'])} / {pct(s['en'])} / {pct(s['zh'])} % |")
L += ["", "### Veredicto (posición natural de la letra en el texto)", "",
      "| checkpoint | preguntas con letra | capa de fijación (p50, norm.) | % cambio entre capas (masa ≥ 0.1) "
      "| % flip legado | % error |", "|---|---:|---:|---:|---:|---:|"]
for m in IDS:
    r = R[m]
    L.append(f"| `{m}` | {r['n']} | {r['fij_p50']:.3f} | {pct(r['cambio'])} % | {pct(r['flip_legado'])} % | "
             f"{pct(r['error'])} % |")
L += ["", "«flip legado» es la métrica que dio 12 % / 43 % en la tanda publicada: solo existe cuando la letra "
      "elegida ≠ la correcta, así que está acotada por la tasa de error (columna de al lado).", "",
      "### Trayectorias lado a lado (masa es/en, ×100, cada 0.1 de profundidad)", "",
      "| capa | " + " | ".join(f"`{m}`" for m in IDS) + " |", "|---:|" + "---:|" * len(IDS)]
for i in range(0, 41, 4):
    L.append(f"| {GRID[i]:.1f} | " + " | ".join(
        f"{pct(R[m]['curva']['es'][i])}/{pct(R[m]['curva']['en'][i])}" for m in IDS) + " |")
L += ["", "(cada celda: es/en)"]

# control de cambio de protocolo
L += ["", "### Control: GRPO recomputados vs tanda publicada (cluster, targets originales, HF generate)", "",
      "| checkpoint | banda | publicado es / en / otro | recomputado es / en / otro |", "|---|---|---:|---:|"]
for m in ("qwen_grpo", "llama_grpo"):
    f = os.path.join(a.ref, m, "probe_arrays.npz")
    if m not in R or not os.path.exists(f):
        continue
    z = np.load(f)
    for lo, hi in BANDAS:
        pub = " / ".join(pct(banda(z[f"tri_all_{k}"], lo, hi)) for k in ("es", "en", "zh"))
        rec = " / ".join(pct(R[m]["bandas"][f"{lo:.2f}-{hi:.2f}"][k]) for k in ("es", "en", "zh"))
        L.append(f"| `{m}` | {lo:.2f}–{hi:.2f} | {pub} | {rec} |")
open(os.path.join(a.dest, "exp5_tabla.md"), "w").write("\n".join(L) + "\n")
json.dump(R, open(os.path.join(a.dest, "exp5_resumen.json"), "w"), indent=1)

# figura
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    for k, m in enumerate(IDS):
        x = ax[k // 3][k % 3]
        for lg, c in (("es", "tab:red"), ("en", "tab:blue"), ("zh", "tab:green")):
            x.plot(GRID, R[m]["curva"][lg], color=c, label=lg)
        x.set_title(m); x.set_xlabel("capa normalizada")
    ax[0][0].legend(); fig.tight_layout(); fig.savefig(os.path.join(a.dest, "exp5_trayectorias.png"), dpi=120)
except Exception as e:
    print("figura no generada:", e)

# borrador de bitácora (hechos, sin interpretación)
B = ["## §GRPO-14 — Logit lens trilingüe en seis checkpoints (BORRADOR, sin interpretar)", "",
     "**Qué se corrió.** `uq/exp5/exp5_run.sh` con `exp5_config.yaml`: base → control → qwen_grpo y "
     "Llama-3.1-8B-Instruct → llama_v2 → llama_grpo, EUNACOM original (1229), generación greedy vLLM "
     "max_new 1024, logit lens con `logit_lens_v2.compute_logit_lens_per_position` y `probe_layerwise.py` "
     "sin modificar, targets reconstruidos (subconjunto exacto de la lista original). Los 6 recomputados "
     "con el mismo pipeline.", "",
     "**Tabla.** Ver `exp5_tabla.md` y `exp5_trayectorias.png`.", "",
     "**Lectura.** PENDIENTE — no interpretar hasta revisar la tabla y el control de cambio de protocolo.", "",
     "**Datos crudos.** `~/higia_runs/exp5/out/<checkpoint>/` (pkl solo en el nodo que corrió cada modelo)."]
open(os.path.join(a.dest, "bitacora_exp5_borrador.md"), "w").write("\n".join(B) + "\n")
print("\n".join(L))
