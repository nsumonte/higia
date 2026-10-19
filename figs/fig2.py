#!/usr/bin/env python3
"""Figura 2 — (a) trayectoria del logit lens (targets v2) por banda de profundidad, 6 checkpoints, dos familias;
(b) curva de WiSE-FT: accuracy (izq.) y NLL (der.) contra α, con d09 marcado. Lee figs/data/figdata.json."""
import numpy as np
import matplotlib.pyplot as plt
from estilo import ACENTO, GRIS, aplicar, datos, letra, guardar

aplicar(); D = datos()
fig = plt.figure(figsize=(7.1, 2.5))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.42)
BANDAS = ["0.00-0.25", "0.25-0.50", "0.50-0.75", "0.75-1.00"]
xt = ["0–¼", "¼–½", "½–¾", "¾–1", "out"]
FAM = {"qwen": ("Qwen3.5-9B", [("base", "base"), ("control", "SFT"), ("qwen_grpo", "SFT+GRPO")]),
       "llama": ("Llama-3.1-8B", [("llama31_instruct", "Instruct"), ("llama_v2", "SFT"), ("llama_grpo", "SFT+GRPO")])}
ESTILO = [("-", "o"), ("--", "s"), (":", "^")]
for k, fam in enumerate(("qwen", "llama")):
    ax = fig.add_subplot(gs[0, k]); letra(ax, "a" if k == 0 else "")
    nom, mods = FAM[fam]
    for (m, lab), (ls, mk) in zip(mods, ESTILO):
        r = D["fig2a"][fam][m]
        for lg, c in (("en", GRIS[1]), ("es", ACENTO)):
            y = [100 * r["bandas"][b][lg] for b in BANDAS] + [100 * r["salida"][lg]]
            ax.plot(range(5), y, ls=ls, marker=mk, ms=2.6, lw=0.9, color=c, label=f"{lab}" if lg == "en" else None)
    ax.set_xticks(range(5), xt); ax.set_xlabel("Normalized depth"); ax.set_ylim(0, 100)
    if k == 0:
        ax.set_ylabel("Lens mass on clinical terms (%)")
    ax.set_title(nom, loc="left")
    ax.legend(loc="upper left", handlelength=2.2, title="grey: English · red: Spanish", title_fontsize=5.8)

ax = fig.add_subplot(gs[0, 2]); letra(ax, "b")
c = D["fig2b"]; al = sorted(c, key=float); a = np.array([float(x) for x in al])
acc = np.array([c[x]["acc"] for x in al]); sd = np.array([c[x]["sd"] or 0 for x in al]); nll = np.array([c[x]["nll"] for x in al])
ax.errorbar(a, acc, yerr=sd, color=GRIS[0], marker="o", ms=3, lw=0.9, capsize=1.5, label="accuracy")
ax.set_ylabel("Accuracy (5 option orders)"); ax.set_xlabel("α (weight on base model)"); ax.set_ylim(0.80, 0.89)
ax2 = ax.twinx(); ax2.spines["right"].set_visible(True); ax2.spines["top"].set_visible(False)
ax2.plot(a, nll, color=GRIS[2], marker="s", ms=2.6, lw=0.9, ls="--", label="NLL")
ax2.set_ylabel("NLL", color=GRIS[1]); ax2.set_ylim(0, 3.6)
i9 = list(al).index("0.9")
ax.scatter(a[i9], acc[i9], s=40, facecolor="none", edgecolor=ACENTO, lw=1.2, zorder=5)
ax2.scatter(a[i9], nll[i9], s=34, facecolor="none", edgecolor=ACENTO, lw=1.2, zorder=5)
ax.annotate("α = 0.9", (a[i9], acc[i9]), xytext=(-30, 8), textcoords="offset points", color=ACENTO, fontsize=6.5)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="lower left"); ax.set_title("WiSE-FT interpolation", loc="left")
guardar(fig, "fig2")
