"""Estilo común de las figuras del paper (npj): fondo blanco, una sans, un acento + grises, sin chartjunk."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ACENTO = "#C4472B"
GRIS = ["#222222", "#5A5A5A", "#8C8C8C", "#BDBDBD", "#E3E3E3"]
AQUI = os.path.dirname(os.path.abspath(__file__))


def aplicar():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.edgecolor": GRIS[0], "axes.labelcolor": GRIS[0], "xtick.color": GRIS[0], "ytick.color": GRIS[0],
        "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def datos():
    return json.load(open(os.path.join(AQUI, "data", "figdata.json")))


def letra(ax, s):
    ax.text(-0.14, 1.06, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def guardar(fig, nombre):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(os.path.join(AQUI, f"{nombre}.{ext}"), **kw)
