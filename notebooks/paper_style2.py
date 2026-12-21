
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

THEMES = {
    "nature": dict(palette=["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"],
                   seq="viridis", face="white", grid=False, lw=1.6, case="lower"),
    "npg":    dict(palette=["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4", "#91D1C2"],
                   seq="viridis", face="white", grid=True, lw=1.6, case="lower"),
    "lancet": dict(palette=["#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F", "#FDAF91", "#ADB6B6"],
                   seq="Blues", face="white", grid=True, lw=1.8, case="upper"),
    "tol":    dict(palette=["#332288", "#CC6677", "#117733", "#DDCC77", "#88CCEE", "#AA4499", "#44AA99"],
                   seq="cividis", face="white", grid=False, lw=1.6, case="lower"),
    "aaas":   dict(palette=["#3B4992", "#EE0000", "#008B45", "#631879", "#008280", "#BB0021", "#808180"],
                   seq="YlGnBu", face="white", grid=False, lw=1.9, case="upper"),
    "jama":   dict(palette=["#374E55", "#DF8F44", "#00A1D5", "#B24745", "#79AF97", "#6A6599", "#80796B"],
                   seq="GnBu", face="#F4F5F6", grid=True, lw=1.7, case="upper"),
}
FONT = ["Arial", "Helvetica", "DejaVu Sans"]
_current = {}

def apply(name):
    t = dict(THEMES[name]); t["name"] = name
    mpl.rcdefaults()
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONT, "font.size": 7,
        "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.facecolor": t["face"], "figure.facecolor": "white", "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": t["grid"],
        "grid.color": "white" if t["face"] != "white" else "#E4E4E4", "grid.linewidth": 0.8,
        "axes.edgecolor": "#3A3A3A", "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "lines.linewidth": t["lw"], "lines.markersize": 4, "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=t["palette"]), "image.cmap": t["seq"],
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "savefig.bbox": "tight",
        "figure.dpi": 150, "figure.constrained_layout.use": True,
    })
    _current.clear(); _current.update(t)
    return t

def dur_colors(n=4):
    cmap = plt.get_cmap(_current["seq"])
    return [cmap(v) for v in np.linspace(0.30, 0.90, n)]

def panel_label(ax, letter, dx=-0.16, dy=1.02):
    letter = letter.upper() if _current.get("case") == "upper" else letter.lower()
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
