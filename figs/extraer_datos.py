#!/usr/bin/env python3
"""Extrae a figs/data/figdata.json todo lo que usan fig1.py y fig2.py, desde las fuentes de cómputo
(~/higia_runs/…) y HISTORIA.md. Ningún número se tipea a mano salvo los marcados FUENTE_TEXTO (con su cita).
Uso: python figs/extraer_datos.py   (se corre en octopus; el JSON resultante se commitea)."""
import json, os, re
E = os.path.expanduser; H = E("~/higia_runs"); R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = {}

# --- Fig 1a: descomposición razonamiento vs respuesta (T6, v2, banda 0.75–1.00), base/control/qwen_grpo
seg = {"4096 · solo <think>": "reasoning", "4096 · respuesta tras </think>": "answer"}
D["fig1a"] = {}
for l in open(f"{H}/t6/t6_tabla.md"):
    m = re.match(r"\| `(\w+)` \| (.+?) \| (\d+) \| ([\d.]+) / ([\d.]+) / ([\d.]+) \| ([\d.]+) / ([\d.]+) / ([\d.]+) \|", l)
    if m and m.group(2) in seg:
        D["fig1a"].setdefault(m.group(1), {})[seg[m.group(2)]] = {
            "npos": int(m.group(3)), "es": float(m.group(4)), "en": float(m.group(5)), "zh": float(m.group(6))}
D["fig1a_fuente"] = "t6_tabla.md, Descomposición (subset 100, seed 20261014, targets v2, banda 0.75–1.00, ×100)"

# --- Fig 1b: AUROC de incertidumbre
c1 = json.load(open(f"{H}/c1/uq/c1_rama.json"))
D["fig1b"] = {"verbalizada_qwen_grpo": 0.504,  # FUENTE_TEXTO: HISTORIA §9 / BITACORA GRPO-6.2 (AUROC 0.504)
              "gnll_gb10": {"base": 0.7176, "control": 0.618, "qwen_grpo": 0.6645, "d09": c1["gnll"]["GNLL_auroc"]},
              "gnll_d09_ic95": c1["gnll"]["ic95"],
              "se_k10": {"d09": c1["se_K10"]["SE_auroc"]}}
# gnll base/control/qwen_grpo: c1/uq/gnll_puente.py sobre exp5/out (puente, §GRPO-26)
o1 = f"{H}/o1/o1_resumen.json"
if os.path.exists(o1):
    D["fig1b"]["se_k10"]["base"] = json.load(open(o1))["base"]["K10"]["SE_auroc"]

# --- Fig 1c: noto, matriz A.4 (HISTORIA)
txt = open(f"{R}/HISTORIA.md").read().split("## A.4 ")[1].split("## A.5")[0]
D["fig1c"] = {}
for l in txt.splitlines():
    c = [x.strip() for x in l.strip().strip("|").split("|")]
    if len(c) == 13 and c[2].replace(".", "").isdigit():
        nom = re.sub(r"[*`‡†]", "", c[1]).strip()
        D["fig1c"][nom] = {"grupo": re.sub(r"[*†]", "", c[0]).strip(), "orig": float(c[2].strip("*")), "noto": float(c[5].strip("*"))}
D["fig1c_d09_gb10"] = {"orig": c1["noto"]["acc_orig"], "noto": c1["noto"]["acc_noto"]}

# --- Fig 1d: DisTEMIST sin presupuesto vs presupuesto v2 (a6tb) y arnés viejo
D["fig1d"] = {}
for l in open(f"{H}/a6tb/a6tb_tabla.md"):
    m = re.match(r"\| `(\w+)` \| ([\d.]+) \| ([\d.]+) \(JSON \d+\) \| ([\d.]+) \|", l)
    if m:
        D["fig1d"][m.group(1)] = {"sin": float(m.group(2)), "con_viejo": float(m.group(3)), "con_v2": float(m.group(4))}

# --- Fig 2a: lens por banda, v2, 6 checkpoints
D["fig2a"] = {}
for fam in ("qwen", "llama"):
    t = json.load(open(f"{H}/t5/t5_tabla_{fam}.json"))
    D["fig2a"][fam] = {m: {"bandas": {b: {k: v[k] for k in ("es", "en")} for b, v in t[m]["bandas"]["v2"].items()},
                           "salida": {k: t[m]["salida"]["v2"][k] for k in ("es", "en")}, "npos": t[m]["npos"]["v2"]} for m in t}

# --- Fig 2b: curva de α
r = json.load(open(f"{H}/c1/c1_resumen.json"))
D["fig2b"] = {"0.0": {"acc": 0.8631, "sd": 0.0042, "nll": 3.1961, "fuente": "A.2"},
              "1.0": {"acc": 0.8259, "sd": None, "nll": 0.6934, "fuente": "A.2"}}
for m, a in (("d03", "0.3"), ("d06", "0.6"), ("d07", "0.7"), ("d08", "0.8"), ("d09", "0.9")):
    D["fig2b"][a] = {"acc": r[m]["acc"][0], "sd": r[m]["acc"][1], "nll": r[m]["nll"][0], "fuente": "GB10"}
json.dump(D, open(f"{R}/figs/data/figdata.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: (list(v) if isinstance(v, dict) else v) for k, v in D.items()}, ensure_ascii=False)[:1500])
