"""Section 4 figure from the v3s2d output pasted by the user (tableD1/D2)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "notebooks"))  # repository: style modules live in notebooks/
import paper_style2 as ps
t = ps.apply("nature")
plt.rcParams["font.sans-serif"] = ["Liberation Sans", "DejaVu Sans"]
BLUE, VERM, GREEN, PINK, ORANGE = t["palette"][:5]
OUT = sys.argv[1]

pipes = ["N2/XGB", "N6/XGB", "N0/XGB", "Nested"]
rows = [("AUC", 0.01), ("AUC", 0.02), ("AUC", 0.03), ("AUC", 0.05),
        ("Brier", 0.005), ("Brier", 0.01), ("Brier", 0.02), ("Brier", 0.03),
        ("Bal. acc.", 0.02), ("Bal. acc.", 0.03), ("Bal. acc.", 0.05)]
# order of columns in pasted output: N0, N2, N6, Nested -> reorder to N2, N6, N0, Nested
raw = {("AUC", 0.01): [240, 240, 240, 240], ("AUC", 0.02): [60, 60, 60, 120],
       ("AUC", 0.03): [30, 60, 60, 60], ("AUC", 0.05): [30, 30, 30, 60],
       ("Brier", 0.005): [240] * 4, ("Brier", 0.01): [240] * 4, ("Brier", 0.02): [60] * 4,
       ("Brier", 0.03): [30, 60, 60, 60],
       ("Bal. acc.", 0.02): [60] * 4, ("Bal. acc.", 0.03): [30, 30, 60, 60], ("Bal. acc.", 0.05): [30] * 4}
M = np.array([[raw[r][1], raw[r][2], raw[r][0], raw[r][3]] for r in rows])  # N2, N6, N0, Nested

fig = plt.figure(figsize=(7.2, 3.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.25, 1.0])
a, b, c = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
levels = {30: 0, 60: 1, 120: 2, 240: 3}
cmap = plt.get_cmap("viridis", 4)
a.imshow(np.vectorize(levels.get)(M), cmap=cmap, vmin=-0.5, vmax=3.5, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        a.text(j, i, f"{M[i, j]} s", ha="center", va="center", fontsize=6.3,
               color="white" if M[i, j] <= 60 else "black")
a.set_xticks(range(4), pipes, rotation=30, ha="right")
a.set_yticks(range(len(rows)), [f"{m}, δ = {d:g}" for m, d in rows])
for y in (3.5, 7.5):
    a.axhline(y, color="white", lw=2)
a.spines[:].set_visible(False); a.tick_params(length=0)
a.set_title("Shortest sufficient duration", fontsize=7.5)
a.text(-0.02, 1.04, "a", transform=a.transAxes, fontsize=9, fontweight="bold", ha="right")

# b: AUC(T) - AUC(240) 95% CI, only intervals were printed
ci = {"N2/XGB": [(-0.030, 0.002), (-0.012, 0.003), (-0.016, -0.000)],
      "N6/XGB": [(-0.033, 0.001), (-0.013, 0.002), (-0.017, -0.001)],
      "N0/XGB": [(-0.024, 0.006), (-0.014, 0.004), (-0.015, 0.001)],
      "Nested": [(-0.050, -0.012), (-0.025, -0.004), (-0.020, -0.004)]}
cols = {"N2/XGB": BLUE, "N6/XGB": VERM, "N0/XGB": GREEN, "Nested": "black"}
y = 0
yt, yl = [], []
for k, d in enumerate([30, 60, 120]):
    for p_i, p in enumerate(pipes):
        lo, hi = ci[p][k]
        b.plot([lo, hi], [y, y], color=cols[p], lw=1.6, solid_capstyle="butt")
        b.plot([lo, lo], [y - 0.25, y + 0.25], color=cols[p], lw=0.8)
        b.plot([hi, hi], [y - 0.25, y + 0.25], color=cols[p], lw=0.8)
        y += 1
    yt.append(y - 2.5); yl.append(f"{d} s vs 240 s"); y += 0.8
for x, ls in ((0, "-"), (-0.01, ":"), (-0.02, "--")):
    b.axvline(x, color="#7F7F7F", lw=0.7, ls=ls)
b.set_yticks(yt, yl); b.invert_yaxis()
b.set_xlabel("AUC(T) − AUC(240 s), 95% bootstrap CI")
b.text(-0.021, -0.9, "δ = 0.02", fontsize=5.8, color="#555555", ha="right")
b.text(-0.011, -0.9, "0.01", fontsize=5.8, color="#555555", ha="right")
from matplotlib.lines import Line2D
b.legend([Line2D([0], [0], color=cols[p], lw=1.6) for p in pipes], pipes, loc="lower left", fontsize=5.8)
b.text(-0.02, 1.04, "b", transform=b.transAxes, fontsize=9, fontweight="bold", ha="right")

# c: subgroup AUCs (240-s score averaged over draws and repetitions)
labels = ["Within female\n(AD 24 / CN 11)", "Within male\n(AD 12 / CN 18)", "All 65", "Sex alone", "Age alone"]
vals = [0.966, 0.954, 0.957, 0.644, 0.436]
los = [0.905, 0.861, 0.909, np.nan, np.nan]
his = [1.00, 1.00, 0.99, np.nan, np.nan]
yy = np.arange(len(labels))
for i in range(len(labels)):
    colr = BLUE if i < 3 else "#7F7F7F"
    c.scatter(vals[i], i, color=colr, s=16, zorder=3, marker="o" if i < 3 else "s")
    if not np.isnan(los[i]):
        c.plot([los[i], his[i]], [i, i], color=colr, lw=1.4)
c.axvline(0.5, color="#7F7F7F", lw=0.7, ls="--")
c.set_yticks(yy, labels); c.invert_yaxis(); c.set_xlim(0.35, 1.02)
c.set_xlabel("AUC")
c.set_title("Demographic checks", fontsize=7.5)
c.text(-0.02, 1.04, "c", transform=c.transAxes, fontsize=9, fontweight="bold", ha="right")
fig.savefig(f"{OUT}/FigR_sufficient_demographic.png", dpi=300)
fig.savefig(f"{OUT}/FigR_sufficient_demographic.pdf")
print("ok")
