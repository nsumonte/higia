#!/usr/bin/env python3
"""Figura 1 — las cuatro disociaciones (panel 2×2). Lee figs/data/figdata.json (extraer_datos.py).
(a) idioma interno: razonamiento vs respuesta; (b) incertidumbre; (c) noto; (d) régimen de presupuesto."""
import numpy as np
import matplotlib.pyplot as plt
from estilo import ACENTO, GRIS, aplicar, datos, letra, guardar

aplicar(); D = datos()
fig, axs = plt.subplots(2, 2, figsize=(7.1, 5.4))
plt.subplots_adjust(wspace=0.42, hspace=0.62)

# (a) % de masa en inglés / español en la banda profunda (0.75–1.00), razonamiento vs respuesta
ax = axs[0, 0]; letra(ax, "a")
mods = [("base", "Base"), ("control", "SFT"), ("qwen_grpo", "SFT+GRPO")]
x = np.arange(len(mods)); w = 0.19
for j, (seg, lab_seg, alpha) in enumerate((("reasoning", "reasoning", 1.0), ("answer", "answer", 0.45))):
    en = [D["fig1a"][m][seg]["en"] for m, _ in mods]; es = [D["fig1a"][m][seg]["es"] for m, _ in mods]
    off = (-1.5 + 2 * j) * w
    ax.bar(x + off, en, w, color=GRIS[1], alpha=alpha, label=f"English · {lab_seg}")
    ax.bar(x + off + w, es, w, color=ACENTO, alpha=alpha, label=f"Spanish · {lab_seg}")
ax.set_xticks(x, [l for _, l in mods]); ax.set_ylabel("Lens mass, deep layers (%)")
ax.set_ylim(0, 95); ax.set_title("Internal language: reasoning vs answer", loc="left")
ax.legend(ncol=2, loc="upper left", handlelength=1, columnspacing=0.8, bbox_to_anchor=(0, 1.02))

# (b) AUROC de las señales de incertidumbre
ax = axs[0, 1]; letra(ax, "b")
b = D["fig1b"]; filas = [("Verbal.\n(SFT+\nGRPO)", b["verbalizada_qwen_grpo"], GRIS[3], "v")]
for m, l in (("base", "Base"), ("control", "SFT"), ("qwen_grpo", "SFT+\nGRPO"), ("d09", "WiSE-FT\nα=0.9")):
    filas.append((l, b["gnll_gb10"][m], ACENTO if m == "d09" else GRIS[2], "g"))
for m, l in (("base", "Base"), ("d09", "WiSE-FT\nα=0.9")):
    if m in b["se_k10"]:
        filas.append((l, b["se_k10"][m], ACENTO if m == "d09" else GRIS[1], "s"))
xs = np.arange(len(filas))
ax.bar(xs, [f[1] for f in filas], 0.65, color=[f[2] for f in filas])
i9 = [k for k, f in enumerate(filas) if f[3] == "g" and f[0].startswith("WiSE")][0]
lo, hi = b["gnll_d09_ic95"]; ax.errorbar(i9, filas[i9][1], yerr=[[filas[i9][1] - lo], [hi - filas[i9][1]]], color=GRIS[0], lw=0.7, capsize=1.5)
ax.axhline(0.5, color=GRIS[0], lw=0.6, ls=":"); ax.axhline(0.65, color=GRIS[2], lw=0.6, ls="--")
ax.text(len(filas) - 0.45, 0.5, "chance", ha="left", va="center", fontsize=6, color=GRIS[0], clip_on=False)
ax.text(len(filas) - 0.45, 0.65, "0.65", ha="left", va="center", fontsize=6, color=GRIS[1], clip_on=False)
for g, nom in (("g", "G-NLL (1 pass)"), ("s", "SE (K = 10)")):
    k = [i for i, f in enumerate(filas) if f[3] == g]
    ax.plot([k[0] - 0.35, k[-1] + 0.35], [0.845, 0.845], color=GRIS[1], lw=0.6)
    ax.text((k[0] + k[-1]) / 2, 0.85, nom, ha="center", va="bottom", fontsize=6, color=GRIS[0])
ax.set_xticks(xs, [f[0] for f in filas], fontsize=5.4); ax.set_ylim(0.45, 0.88); ax.set_ylabel("AUROC (error detection)")
ax.set_title("Uncertainty signals", loc="left", pad=8)

# (c) dumbbell original → noto
ax = axs[1, 0]; letra(ax, "c")
sel = [("qwen27b", "Qwen 27B (teacher)†"), ("Qwen GRPO", "Ours SFT+GRPO"), ("Qwen control (init)", "Ours SFT"),
       ("Qwen base", "Qwen3.5-9B base"), ("medgemma27", "MedGemma-27B"), ("mistral24", "Mistral-24B"),
       ("huatuo8", "HuatuoGPT-o1-8B"), ("Llama GRPO", "Ours Llama SFT+GRPO")]
ys = np.arange(len(sel))[::-1]
for y, (k, lab) in zip(ys, sel):
    r = D["fig1c"][k]; c = ACENTO if lab.startswith("Ours") else GRIS[1]
    ax.plot([r["noto"], r["orig"]], [y, y], color=GRIS[3], lw=1.6, zorder=1, solid_capstyle="round")
    ax.scatter(r["orig"], y, s=14, color=c, zorder=2); ax.scatter(r["noto"], y, s=14, facecolor="white", edgecolor=c, lw=0.9, zorder=3)
ax.set_yticks(ys, [l for _, l in sel]); ax.set_xlim(0, 1); ax.set_xlabel("Accuracy (EUNACOM, n = 1229)")
ax.scatter([], [], s=14, color=GRIS[1], label="original"); ax.scatter([], [], s=14, facecolor="white", edgecolor=GRIS[1], label="none-of-the-above")
ax.legend(loc="upper left", handletextpad=0.2); ax.set_title("Eliminating the correct option", loc="left")

# (d) DisTEMIST con y sin presupuesto de razonamiento
ax = axs[1, 1]; letra(ax, "d")
mods = [("base", "Base"), ("control", "SFT"), ("d03", "WiSE-FT\nα=0.3"), ("v9", "SFT v9"), ("eu_v7", "SFT v7")]
x = np.arange(len(mods)); w = 0.36; d = D["fig1d"]
ax.bar(x - w / 2, [d[m]["sin"] for m, _ in mods], w, color=GRIS[3], label="no budget")
ax.bar(x + w / 2, [d[m]["con_v2"] for m, _ in mods], w, color=ACENTO, label="2048-token budget")
k7 = [i for i, (m, _) in enumerate(mods) if m == "eu_v7"][0]
ax.scatter(k7 + w / 2, d["eu_v7"]["con_viejo"], marker="x", s=16, color=GRIS[0], lw=0.8, zorder=3, label="buggy harness (retracted)")
ax.set_xticks(x, [l for _, l in mods]); ax.set_ylabel("Exact-match F1 (DisTEMIST)"); ax.set_ylim(0, 0.75)
ax.legend(loc="upper left", ncol=2, columnspacing=0.8); ax.set_title("Reasoning regime", loc="left")
guardar(fig, "fig1")
