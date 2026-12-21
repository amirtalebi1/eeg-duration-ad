"""New Methods figures for Section 3 (Nature theme), from saved project CSVs."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "notebooks"))  # repository: style modules live in notebooks/
import paper_style2 as ps

ROOT = Path(sys.argv[1])          # .../eeg_duration_paper
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
t = ps.apply("nature")
plt.rcParams["font.sans-serif"] = ["Liberation Sans", "DejaVu Sans"]
BLUE, VERM, GREEN, PINK, ORANGE, SKY = t["palette"][:6]
GC = {"AD": BLUE, "CN": VERM}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def label(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight="bold",
            ha="right", va="bottom")


# ---------------------------------------------------------------- cohort
man = pd.read_csv(ROOT / "data/dataset_manifest.csv")
man = man[man.diagnosis.isin(["AD", "CN"])].copy()
av = pd.read_csv(ROOT / "data/segment_availability_per_participant.csv")
man = man.merge(av[["subject", "segments_30s"]], on="subject")
man["blocks"] = man["segments_30s"] // 8
man["minutes"] = man["duration_sec"] / 60
assert len(man) == 65 and man.blocks.sum() == 194 and man.segments_30s.sum() == 1743

rng = np.random.default_rng(0)
fig = plt.figure(figsize=(7.2, 4.6))
gs = fig.add_gridspec(2, 6)
axA, axB, axC = fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6])
axD, axE = fig.add_subplot(gs[1, 0:4]), fig.add_subplot(gs[1, 4:6])

for ax, col, ylab in ((axA, "age", "Age (years)"), (axB, "MMSE", "MMSE score")):
    for i, g in enumerate(["AD", "CN"]):
        v = man.loc[man.diagnosis == g, col].to_numpy(float)
        ax.boxplot(v, positions=[i], widths=0.5, showfliers=False,
                   medianprops=dict(color="black", lw=1), boxprops=dict(lw=0.7),
                   whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
        ax.scatter(i + rng.uniform(-0.14, 0.14, len(v)), v, s=9, color=GC[g], alpha=0.8, lw=0, zorder=3)
    ax.set_xticks([0, 1], [f"AD (n = 36)", f"CN (n = 29)"])
    ax.set_ylabel(ylab)
axB.set_ylim(0, 31.5)
label(axA, "a"); label(axB, "b")

sex = man.groupby(["diagnosis", "gender"]).size().unstack()
x = np.arange(2)
axC.bar(x - 0.18, sex.loc[["AD", "CN"], "F"], 0.34, color="#7F7F7F", label="Female")
axC.bar(x + 0.18, sex.loc[["AD", "CN"], "M"], 0.34, color="#CFCFCF", label="Male")
for xi, g in zip(x, ["AD", "CN"]):
    axC.text(xi - 0.18, sex.loc[g, "F"] + 0.4, int(sex.loc[g, "F"]), ha="center", fontsize=6.5)
    axC.text(xi + 0.18, sex.loc[g, "M"] + 0.4, int(sex.loc[g, "M"]), ha="center", fontsize=6.5)
axC.set_xticks(x, ["AD", "CN"]); axC.set_ylabel("Participants"); axC.legend(loc="upper right")
axC.set_ylim(0, 28)
label(axC, "c")

d = man.sort_values(["diagnosis", "minutes"]).reset_index(drop=True)
for i, r in d.iterrows():
    axD.plot([0, r.minutes], [i, i], color=GC[r.diagnosis], lw=1.0, alpha=0.55)
    axD.scatter(r.minutes, i, s=7, color=GC[r.diagnosis], zorder=3, lw=0)
axD.axvline(4, color="black", ls="--", lw=0.8)
axD.text(4.2, -1.5, "240 s (longest window)", fontsize=6.5, va="top")
axD.set_yticks([17.5, 50], ["AD", "CN"]); axD.tick_params(axis="y", length=0)
axD.set_xlabel("Preprocessed recording length (min)")
axD.set_xlim(0, 22.5); axD.set_ylim(-4, len(d))
label(axD, "d")

bins = np.arange(0.5, 6.0, 1)
for g, off in (("AD", -0.18), ("CN", 0.18)):
    c = man[man.diagnosis == g].blocks.value_counts().reindex(range(1, 6), fill_value=0)
    axE.bar(c.index + off, c.values, 0.34, color=GC[g], label=g)
    for k, v in c.items():
        if v:
            axE.text(k + off, v + 0.4, v, ha="center", fontsize=6)
axE.set_xticks(range(1, 6)); axE.set_xlabel("Complete 240-s blocks per participant")
axE.set_ylabel("Participants"); axE.legend(loc="upper right")
label(axE, "e")
save(fig, "FigM_cohort")

# ---------------------------------------------------------------- raw vs preprocessed correlation
rc = pd.read_csv(ROOT / "data/raw_vs_preprocessed_correlation.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
for i, g in enumerate(["AD", "CN"]):
    s = rc[rc.diagnosis == g]
    for _, r in s.iterrows():
        a1.plot([i * 2.6, i * 2.6 + 1], [r.raw_mean, r.processed_mean], color=GC[g], lw=0.5, alpha=0.45)
    a1.scatter(np.full(len(s), i * 2.6), s.raw_mean, s=8, color=GC[g], lw=0, zorder=3)
    a1.scatter(np.full(len(s), i * 2.6 + 1), s.processed_mean, s=8, color=GC[g], lw=0, zorder=3)
a1.set_xticks([0, 1, 2.6, 3.6], ["AD\nraw", "AD\npreproc.", "CN\nraw", "CN\npreproc."])
a1.set_ylabel("Mean inter-channel correlation\n(first 30 s, 1-45 Hz)")
label(a1, "a")
for g in ["AD", "CN"]:
    s = rc[rc.diagnosis == g]
    a2.scatter(s.raw_mean, s.processed_mean, s=10, color=GC[g], label=f"{g} (n = {len(s)})", lw=0, alpha=0.85)
a2.plot([0.5, 1], [0.5, 1], color="#7F7F7F", ls="--", lw=0.8)
a2.set_xlabel("Raw recording"); a2.set_ylabel("Preprocessed recording")
a2.set_xlim(0.5, 1.01); a2.set_ylim(0.5, 1.01); a2.set_aspect("equal")
a2.legend(loc="lower right")
label(a2, "b")
save(fig, "FigM_raw_vs_preproc")

# ---------------------------------------------------------------- feature blocks x sets
blocks = [("B", "Base spectral", 247), ("S", "Extended spectral", 437), ("K", "Coherence", 855),
          ("W", "wPLI", 855), ("I", "Imag. coherency", 855), ("SC", "Sub-band coherence", 1368),
          ("K2", "Coherence, 2-s epochs", 855), ("D", "Derived connectivity", 510), ("X", "Complexity", 57)]
sets = {"N0": ["B", "S", "K"], "N1": ["B", "S", "K", "I"], "N2": ["B", "S", "K", "SC"],
        "N3": ["B", "S", "X"], "N4": ["B", "S", "D"], "N5": ["B", "S", "K", "I", "D", "X"],
        "N6": [b for b, _, _ in blocks]}
cnt = {b: n for b, _, n in blocks}
tot = {s: sum(cnt[b] for b in v) for s, v in sets.items()}
assert tot == {"N0": 1539, "N1": 2394, "N2": 2907, "N3": 741, "N4": 1194, "N5": 2961, "N6": 6039}

fig = plt.figure(figsize=(7.2, 3.3))
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 2.3, 1.1])
a0, a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
yy = np.arange(len(blocks))[::-1]
isconn = lambda b: b in ("K", "W", "I", "SC", "K2", "D")
a0.barh(yy, [n for _, _, n in blocks], color=[SKY if isconn(b) else ORANGE for b, _, _ in blocks])
for y, (b, nm, n) in zip(yy, blocks):
    a0.text(n + 30, y, f"{n:,}", va="center", fontsize=6)
a0.set_yticks(yy, [f"{nm} ({b})" for b, nm, _ in blocks])
a0.set_xlabel("Features per block"); a0.set_xlim(0, 1750)
label(a0, "a")
names = list(sets)
for j, s in enumerate(names):
    for y, (b, _, _) in zip(yy, blocks):
        on = b in sets[s]
        face = (GREEN if s == "N2" else "#4D4D4D") if on else "white"
        a1.scatter(j, y, s=55, facecolor=face, edgecolor="#4D4D4D", lw=0.6, zorder=3)
    on_y = [y for y, (b, _, _) in zip(yy, blocks) if b in sets[s]]
    a1.plot([j, j], [min(on_y), max(on_y)], color=GREEN if s == "N2" else "#4D4D4D", lw=1.2, zorder=2)
    a1.text(j, len(blocks) - 0.2, f"{tot[s]:,}", ha="center", fontsize=6.3)
a1.text(len(names) / 2 - 0.5, len(blocks) + 0.45, "Total features", ha="center", fontsize=6.5)
a1.set_xticks(range(len(names)), names); a1.set_yticks([])
a1.set_xlim(-0.6, len(names) - 0.4); a1.set_ylim(-0.6, len(blocks) + 0.8)
a1.spines["left"].set_visible(False)
a1.set_xlabel("Feature set (N2 = primary)")
label(a1, "b")
# bands panel
bands = [("delta", 1, 4), ("theta", 4, 8), ("alpha", 8, 13), ("beta", 13, 30), ("gamma", 30, 45)]
subs = [("δ1", 1, 2), ("δ2", 2, 4), ("θ1", 4, 6), ("θ2", 6, 8), ("α1", 8, 10), ("α2", 10, 13),
        ("β1", 13, 20), ("β2", 20, 30)]
cols = ["#BBBBBB", "#999999"]
for k, (n, lo, hi) in enumerate(bands):
    a2.barh(1, hi - lo, left=lo, color=cols[k % 2], edgecolor="white", height=0.6)
    a2.text(np.sqrt(lo * hi), 1, {"delta": "δ", "theta": "θ", "alpha": "α", "beta": "β", "gamma": "γ"}[n],
            ha="center", va="center", fontsize=7)
for k, (n, lo, hi) in enumerate(subs):
    a2.barh(0, hi - lo, left=lo, color=[SKY, "#9ED3F0"][k % 2], edgecolor="white", height=0.6)
    a2.text(np.sqrt(lo * hi), 0, n, ha="center", va="center", fontsize=5.5)
a2.set_xscale("log"); a2.set_xlim(1, 45)
a2.set_xticks([1, 2, 4, 8, 13, 30, 45], ["1", "2", "4", "8", "13", "30", "45"])
a2.minorticks_off()
a2.set_yticks([1, 0], ["5 bands", "8 sub-bands"]); a2.set_xlabel("Frequency (Hz, log scale)")
a2.set_ylim(-0.6, 1.6)
label(a2, "c")
save(fig, "FigM_feature_sets")


# ---------------------------------------------------------------- preprocessing schematic
def box(ax, x, y, w, h, title, sub, fc, ec, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.018",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=7.2,
            fontweight="bold" if bold else "normal")
    ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=6.2, color="#333333")


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#4D4D4D", mutation_scale=8))


fig, ax = plt.subplots(figsize=(7.2, 2.7))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.add_patch(FancyBboxPatch((0.005, 0.55), 0.99, 0.42, boxstyle="round,pad=0,rounding_size=0.02",
                            fc="#F2F2F2", ec="none"))
ax.text(0.015, 0.93, "Dataset authors' preprocessing (derivatives, used as distributed)", fontsize=6.8,
        color="#4D4D4D", va="center")
w, h, y = 0.175, 0.24, 0.6
xs = [0.015, 0.212, 0.409, 0.606, 0.803]
items = [("Raw EEG", "19 ch, 500 Hz, eyes closed"), ("Band-pass", "Butterworth 0.5-45 Hz"),
         ("Re-reference", "A1-A2 (mastoids)"), ("ASR", "0.5-s windows, SD cutoff 17"),
         ("ICA + ICLabel", "eye and jaw components removed")]
for x, (tt, s) in zip(xs, items):
    box(ax, x, y, w, h, tt, s, "white", "#9E9E9E")
for a, b in zip(xs[:-1], xs[1:]):
    arrow(ax, a + w, y + h / 2, b, y + h / 2)
ax.add_patch(FancyBboxPatch((0.005, 0.02), 0.99, 0.46, boxstyle="round,pad=0,rounding_size=0.02",
                            fc="white", ec="#9E9E9E", ls="--", lw=0.7))
ax.text(0.985, 0.43, "Our processing (all participants, label-free)", fontsize=6.8, color="#4D4D4D",
        ha="right", va="center")
y2 = 0.05
xs2 = [0.015, 0.212, 0.409, 0.606, 0.803]
items2 = [("Common average", "subtract mean of 19 ch"), ("30-s segments", "non-overlapping, n = 1,743"),
          ("240-s blocks", "8 consecutive segments, n = 194"), ("Features", "per segment, 9 blocks"),
          ("Artifact flag", "robust z > 5 (sensitivity only)")]
fcs = ["#E3F0F9", "#E3F0F9", "#E3F0F9", "#E3F0F9", "#FBE9DF"]
ecs = [BLUE, BLUE, BLUE, BLUE, VERM]
for x, (tt, s), fc, ec in zip(xs2, items2, fcs, ecs):
    box(ax, x, y2, w, h, tt, s, fc, ec)
for a, b in zip(xs2[:-1], xs2[1:]):
    arrow(ax, a + w, y2 + h / 2, b, y2 + h / 2)
h2top = y2 + h
ax.plot([xs[-1] + w / 2, xs[-1] + w / 2, xs2[0] + w / 2], [y, 0.335, 0.335], color="#4D4D4D", lw=0.8)
arrow(ax, xs2[0] + w / 2, 0.335, xs2[0] + w / 2, h2top)
save(fig, "FigM_preprocessing")
print("done", sorted(p.name for p in OUT.iterdir()))
