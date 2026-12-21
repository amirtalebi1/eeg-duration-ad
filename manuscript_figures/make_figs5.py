"""External-validation figures (CAUEEG, runs cau0-cau7) for AD draft - 4.
All numbers are hard-coded from the outputs Hadis pasted (cau0, cau1, cau3b,
cau5, cau6, cau7) and from the internal v3s2 tables (tableS2_1, table8, table9).
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "notebooks"))  # repository: style modules live in notebooks/
import paper_style2 as ps
t = ps.apply("nature")
plt.rcParams["font.sans-serif"] = ["Liberation Sans", "DejaVu Sans"]
BLUE, VERM, GREEN, PINK, ORANGE, SKY, BLACK = t["palette"]
OUT = sys.argv[1]
D = [30, 60, 120, 240]
X = np.arange(4)
DL = ["30 s", "60 s", "120 s", "240 s"]


def tag(ax, s, x=-0.02, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right")


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- flow
def box(ax, x, y, w, h, txt, fc="white", ec="black", fs=6.6, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                fc=fc, ec=ec, lw=0.8))
    ax.text(x, y, txt, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            linespacing=1.25)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black",
                                                                     shrinkA=0, shrinkB=0, mutation_scale=7))


fig, ax = plt.subplots(figsize=(6.6, 4.3))
ax.set_xlim(0.15, 1.0); ax.set_ylim(0, 1); ax.axis("off")
box(ax, 0.40, 0.93, 0.42, 0.09, "CAUEEG: 1,379 routine clinical recordings\n200 Hz, 19 channels (10-20), no patient ID, sex or MMSE")
arrow(ax, 0.40, 0.885, 0.40, 0.815)
box(ax, 0.83, 0.85, 0.30, 0.10, "Excluded: 690 recordings\nMCI, vascular dementia, FTD,\nParkinson, TGA, NPH, other", fc="#f2f2f2", fs=6.0)
ax.plot([0.40, 0.68], [0.85, 0.85], color="black", lw=0.8)
box(ax, 0.40, 0.77, 0.42, 0.09, "AD 230 (189 late-onset, 41 early-onset), age 75.7\nCN 459 (260 cb_normal, 186 smi, 13 other), age 65.1")
arrow(ax, 0.40, 0.725, 0.40, 0.655)
box(ax, 0.83, 0.69, 0.30, 0.09, "Fewer than 8 clean eyes-closed\n30-s segments", fc="#f2f2f2", fs=6.0)
ax.plot([0.40, 0.68], [0.69, 0.69], color="black", lw=0.8)
box(ax, 0.40, 0.61, 0.42, 0.09, "S8_all: >= 8 eyes-closed 30-s segments\nAD 119 (age 73.9) / CN 174 (age 65.3)")
arrow(ax, 0.40, 0.565, 0.40, 0.475)
box(ax, 0.83, 0.52, 0.30, 0.09, "Not matched: 31 AD, 86 CN\n(1:1 nearest age, caliper 2 y)", fc="#f2f2f2", fs=6.0)
ax.plot([0.40, 0.68], [0.52, 0.52], color="black", lw=0.8)
box(ax, 0.40, 0.42, 0.42, 0.11, "Main external test set: S8_agematched\nAD 88 / CN 88, mean age 70.8 / 70.8\nQC gate passed (max property AUC 0.672)",
    fc="#e6f0f8", ec=BLUE, bold=True)
arrow(ax, 0.40, 0.365, 0.40, 0.285)
box(ax, 0.40, 0.23, 0.42, 0.11, "Cleaning (0.5-45 Hz, ASR 17, CAR, ICA + ICLabel),\nresampling to 500 Hz, N2 features\n2,040 segments; blocks of 8 time-ordered segments")
arrow(ax, 0.40, 0.175, 0.40, 0.105)
box(ax, 0.40, 0.06, 0.42, 0.09, "Frozen N2 + XGB (fitted on all 65 ds004504 participants)\napplied once; 30, 60, 120, 240 s and full recording")
box(ax, 0.83, 0.30, 0.30, 0.20, "Sensitivity sets\nSA2: unbroken 240 s runs\n29 AD / 28 CN; age-matched 17 / 17\nSA3: S8_all, 119 / 174\nSA4: CN subtypes\n(without smi 88 / 43; hc + cb 88 / 42)",
    fc="#f2f2f2", fs=5.9)
save(fig, "FigE_flow")

# ---------------------------------------------------------------- QC gate
props = ["age", "dur_s", "med_abs_uV", "med_ch_sd_uV", "avgref_idx", "hf41_48_over_31_39",
         "line60_over_31_39", "n_seg", "n_montage_ev", "n_filter_ev", "n_artifact_ev", "rel_alpha_INFO"]
plab = ["Age", "Recording length", "Median |amplitude|", "Median channel SD", "Average-reference index",
        "41-48 / 31-39 Hz power", "60 Hz / 31-39 Hz power", "Number of EC segments", "Montage-change events",
        "Filter-change events", "Artifact events", "Relative alpha (disease signal)"]
sets = ["S8_all\n119/174", "S8_agematched\n88/88 (main)", "S240_all\n29/28", "S240_agematched\n17/17"]
G = np.array([[0.750, 0.506, 0.735, 0.509], [0.748, 0.672, 0.635, 0.595], [0.579, 0.542, 0.530, 0.517],
              [0.620, 0.594, 0.611, 0.609], [0.551, 0.532, 0.586, 0.516], [0.637, 0.641, 0.642, 0.720],
              [0.646, 0.644, 0.693, 0.657], [0.534, 0.519, 0.601, 0.651], [0.504, 0.506, np.nan, np.nan],
              [0.510, 0.511, 0.518, np.nan], [0.641, 0.618, 0.593, 0.631], [0.724, 0.770, 0.741, 0.682]])
fig, ax = plt.subplots(figsize=(5.0, 4.4))
im = ax.imshow(np.ma.masked_invalid(G), cmap="Reds", vmin=0.5, vmax=0.85, aspect="auto")
for i in range(G.shape[0]):
    for j in range(G.shape[1]):
        v = G[i, j]
        s = "n/a" if np.isnan(v) else f"{v:.3f}"
        ax.text(j, i, s, ha="center", va="center", fontsize=6.3,
                color="white" if (not np.isnan(v) and v >= 0.745) else "black",
                fontweight="bold" if (not np.isnan(v) and v >= 0.745 and i < 11) else "normal")
ax.set_xticks(range(4), sets, fontsize=6.5)
ax.set_yticks(range(len(plab)), plab, fontsize=6.6)
ax.axhline(10.5, color="black", lw=0.8)
ax.add_patch(plt.Rectangle((0.5, -0.5), 1, 11, fill=False, ec=BLUE, lw=1.6))
ax.tick_params(length=0); ax.spines[:].set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("max(AUC, 1 - AUC)", fontsize=6.5)
cb.ax.tick_params(labelsize=6)
ax.set_title("Label-free QC gate (rule: fail if a recording property > ~0.75)", fontsize=7)
save(fig, "FigE_qcgate")

# ---------------------------------------------------------------- discrimination
int_auc = [0.926, 0.934, 0.930, 0.938]; int_lo = [0.874, 0.884, 0.877, 0.889]; int_hi = [0.964, 0.971, 0.969, 0.974]
nest_auc = [0.878, 0.894, 0.897, 0.908]
ext_auc = [0.788, 0.779, 0.785, 0.788]; ext_lo = [0.719, 0.708, 0.714, 0.721]; ext_hi = [0.852, 0.846, 0.849, 0.852]
sa6_auc = [0.791, 0.782, 0.789, 0.791]
int_br = [0.116, 0.108, 0.112, 0.101]; ext_br = [0.286, 0.287, 0.286, 0.289]; sa6_br = [0.220, 0.220, 0.214, 0.218]
int_sens = [0.822, 0.825, 0.810, 0.820]; int_spec = [0.877, 0.877, 0.884, 0.893]
ext_sens = [0.937, 0.937, 0.937, 0.949]; ext_spec = [0.352, 0.301, 0.335, 0.330]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
a = axs[0]
a.errorbar(X - 0.06, int_auc, yerr=[np.subtract(int_auc, int_lo), np.subtract(int_hi, int_auc)], fmt="o-", color=BLUE,
           ms=3.5, capsize=2, lw=1.2, label="Internal, N2 (ds004504)")
a.plot(X, nest_auc, "s--", color=BLACK, ms=3, lw=1.0, label="Internal, nested")
a.errorbar(X + 0.06, ext_auc, yerr=[np.subtract(ext_auc, ext_lo), np.subtract(ext_hi, ext_auc)], fmt="o-", color=VERM,
           ms=3.5, capsize=2, lw=1.2, label="External, N2 (CAUEEG)")
a.plot(X + 0.12, sa6_auc, "^:", color=ORANGE, ms=3, lw=1.0, label="External, harmonized (SA6)")
a.set_xticks(X, DL); a.set_ylabel("AUC"); a.set_ylim(0.5, 1.0); a.legend(fontsize=5.2, frameon=False, loc="lower center", ncol=2, columnspacing=0.8, handlelength=1.6)
tag(a, "a")
b = axs[1]
b.plot(X, int_br, "o-", color=BLUE, ms=3.5, lw=1.2, label="Internal, N2")
b.plot(X, ext_br, "o-", color=VERM, ms=3.5, lw=1.2, label="External, N2")
b.plot(X, sa6_br, "^:", color=ORANGE, ms=3, lw=1.0, label="External, harmonized")
b.axhline(0.25, color="grey", lw=0.6, ls="--"); b.text(3.1, 0.252, "uninformative (0.25)", fontsize=5.3, ha="right", va="bottom", color="grey")
b.set_xticks(X, DL); b.set_ylabel("Brier score (lower is better)"); b.set_ylim(0, 0.33)
b.legend(fontsize=5.4, frameon=False, loc="center left"); tag(b, "b")
c = axs[2]
c.plot(X, int_sens, "o-", color=BLUE, ms=3.5, lw=1.2, label="Sensitivity, internal")
c.plot(X, int_spec, "s--", color=BLUE, ms=3.2, lw=1.0, label="Specificity, internal")
c.plot(X, ext_sens, "o-", color=VERM, ms=3.5, lw=1.2, label="Sensitivity, external")
c.plot(X, ext_spec, "s--", color=VERM, ms=3.2, lw=1.0, label="Specificity, external")
c.set_xticks(X, DL); c.set_ylabel("Proportion (threshold 0.5)"); c.set_ylim(0, 1.05)
c.legend(fontsize=5.4, frameon=False, loc="center right"); tag(c, "c")
fig.tight_layout(w_pad=1.2)
save(fig, "FigE_discrimination")

# ---------------------------------------------------------------- calibration
int_sl = [0.666, 0.796, 0.802, 0.910]; int_sl_lo = [0.544, 0.647, 0.647, 0.734]; int_sl_hi = [1.300, 1.608, 1.446, 1.697]
ext_sl = [0.408, 0.420, 0.444, 0.461]; ext_sl_lo = [0.285, 0.298, 0.317, 0.331]; ext_sl_hi = [0.575, 0.593, 0.626, 0.642]
rec_sl = [0.564, 0.531, 0.557, 0.505]
int_ci = [0.616, 0.559, 0.558, 0.448]; int_ci_lo = [-0.242, -0.192, -0.189, -0.238]; int_ci_hi = [1.373, 1.235, 1.212, 1.065]
ext_ci = [-2.768, -2.626, -2.562, -2.623]; ext_ci_lo = [-3.258, -3.085, -2.996, -3.045]; ext_ci_hi = [-2.297, -2.168, -2.134, -2.189]
rec_ci = [-2.265, -2.363, -2.339, -2.700]
mp_ad = [0.898, 0.894, 0.895, 0.901]; mp_cn = [0.636, 0.651, 0.651, 0.667]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
a = axs[0]
a.errorbar(X - 0.08, int_sl, yerr=[np.subtract(int_sl, int_sl_lo), np.subtract(int_sl_hi, int_sl)], fmt="o-", color=BLUE, ms=3.5, capsize=2, lw=1.2, label="Internal")
a.errorbar(X + 0.0, ext_sl, yerr=[np.subtract(ext_sl, ext_sl_lo), np.subtract(ext_sl_hi, ext_sl)], fmt="o-", color=VERM, ms=3.5, capsize=2, lw=1.2, label="External, raw")
a.plot(X + 0.08, rec_sl, "^:", color=PINK, ms=3, lw=1.0, label="External, ds004504 map")
a.axhline(1, color="grey", lw=0.6, ls="--"); a.set_xticks(X, DL); a.set_ylabel("Calibration slope (ideal 1)")
a.set_ylim(0, 1.8); a.legend(fontsize=5.4, frameon=False, loc="upper left"); tag(a, "a")
b = axs[1]
b.errorbar(X - 0.08, int_ci, yerr=[np.subtract(int_ci, int_ci_lo), np.subtract(int_ci_hi, int_ci)], fmt="o-", color=BLUE, ms=3.5, capsize=2, lw=1.2, label="Internal")
b.errorbar(X, ext_ci, yerr=[np.subtract(ext_ci, ext_ci_lo), np.subtract(ext_ci_hi, ext_ci)], fmt="o-", color=VERM, ms=3.5, capsize=2, lw=1.2, label="External, raw")
b.plot(X + 0.08, rec_ci, "^:", color=PINK, ms=3, lw=1.0, label="External, ds004504 map")
b.axhline(0, color="grey", lw=0.6, ls="--"); b.set_xticks(X, DL); b.set_ylabel("Calibration-in-the-large (ideal 0)")
b.set_ylim(-3.6, 1.6); b.legend(fontsize=5.4, frameon=False, loc="center right"); tag(b, "b")
c = axs[2]
w = 0.36
c.bar(X - w / 2, mp_ad, w, color=VERM, label="AD (n = 88)")
c.bar(X + w / 2, mp_cn, w, color=SKY, label="CN (n = 88)")
c.axhline(0.5, color="black", lw=0.7, ls="--")
c.set_xticks(X, DL); c.set_ylabel("Mean predicted P(AD), external"); c.set_ylim(0, 1.05)
c.legend(fontsize=5.4, frameon=False, loc="upper right", ncol=2); tag(c, "c")
fig.tight_layout(w_pad=1.2)
save(fig, "FigE_calibration")

# ---------------------------------------------------------------- stability
int_icc = [0.880, 0.919, 0.932, 0.945]; ext_icc = [0.773, 0.820, 0.843, 0.864]
int_sd = [0.104, 0.082, 0.074, 0.064]; ext_sd = [0.105, 0.085, 0.061, 0.051]
int_ag = [0.935, 0.945, 0.951, 0.955]; ext_ag = [0.921, 0.947, 0.947, 0.974]
ext_icc_n0 = [0.748, 0.802, 0.859, 0.863]; ext_icc_n6 = [0.767, 0.809, 0.840, 0.875]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
for k, (a, ii, ee, yl, lim) in enumerate(zip(axs, [int_icc, int_sd, int_ag], [ext_icc, ext_sd, ext_ag],
                                             ["Logit ICC (higher = more stable)", "Within-recording SD of P(AD)", "Class agreement"],
                                             [(0.7, 1.0), (0, 0.13), (0.88, 1.01)])):
    a.plot(X, ii, "o-", color=BLUE, ms=3.5, lw=1.2, label="Internal, N2 (64 participants)")
    a.plot(X, ee, "o-", color=VERM, ms=3.5, lw=1.2, label="External, N2 (19 recordings)")
    if k == 0:
        a.plot(X, ext_icc_n0, ":", color=GREEN, lw=0.9, label="External, N0")
        a.plot(X, ext_icc_n6, ":", color=PINK, lw=0.9, label="External, N6")
    a.set_xticks(X, DL); a.set_ylabel(yl); a.set_ylim(*lim); tag(a, "abc"[k])
axs[0].legend(fontsize=5.3, frameon=False, loc="lower right")
fig.tight_layout(w_pad=1.2)
save(fig, "FigE_stability")

# ---------------------------------------------------------------- sensitivity forest
rows = [  # label, n, auc30, ci30, auc240, ci240, group
    ("Main: S8 age-matched, N2", "88/88", 0.788, (0.719, 0.852), 0.788, (0.721, 0.852), 0),
    ("Secondary model N0", "88/88", 0.786, (0.717, 0.851), 0.778, (0.707, 0.844), 0),
    ("Secondary model N6", "88/88", 0.780, (0.710, 0.847), 0.777, (0.706, 0.844), 0),
    ("SA1: ASR cutoff 20", "88/88", 0.784, (0.714, 0.849), 0.777, (0.707, 0.842), 1),
    ("SA2: unbroken 240 s, all", "29/28", 0.740, (0.605, 0.860), 0.770, (0.644, 0.875), 1),
    ("SA2: unbroken 240 s, age-matched", "17/17", 0.749, (0.566, 0.902), 0.764, (0.580, 0.902), 1),
    ("SA3: S8, not age-matched", "119/174", 0.810, (0.758, 0.856), 0.818, (0.768, 0.863), 1),
    ("SA4: CN without smi*", "88/43", 0.860, (0.793, 0.921), 0.863, (0.801, 0.919), 1),
    ("SA4: CN = hc + cb only*", "88/42", 0.871, (0.806, 0.928), 0.871, (0.810, 0.926), 1),
    ("Descriptive: CN = smi only*", "88/45", 0.722, (0.630, 0.809), 0.717, (0.622, 0.806), 1),
    ("SA6: label-free harmonization", "88/88", 0.791, (0.723, 0.853), 0.791, (0.724, 0.852), 1),
]
fig, ax = plt.subplots(figsize=(6.2, 3.9))
n = len(rows)
for i, (lab, nn, a30, c30, a240, c240, g) in enumerate(rows):
    y = n - 1 - i
    ax.plot(c30, [y + 0.15] * 2, color=SKY, lw=1.4); ax.plot(a30, y + 0.15, "o", color=SKY, ms=3.5)
    ax.plot(c240, [y - 0.15] * 2, color=VERM, lw=1.4); ax.plot(a240, y - 0.15, "s", color=VERM, ms=3.3)
    ax.text(0.505, y, nn, fontsize=6.2, va="center")
y5 = -1.0
ax.plot([0.765, 0.797], [y5, y5], color="grey", lw=4, alpha=0.6, solid_capstyle="butt")
ax.text(0.505, y5, "88/88", fontsize=6.2, va="center")
ax.set_yticks(list(range(n - 1, -1, -1)) + [y5], [r[0] for r in rows] + ["SA5: seeds 42-51 (range, all durations)"], fontsize=6.6)
ax.axvline(0.938, color=BLUE, lw=0.8, ls="--"); ax.text(0.942, n + 0.05, "internal\nN2, 240 s", fontsize=5.6, color=BLUE, ha="left", va="bottom")
ax.axvline(0.908, color=BLACK, lw=0.8, ls=":"); ax.text(0.904, n + 0.05, "internal\nnested, 240 s", fontsize=5.6, ha="right", va="bottom")
ax.axvline(0.5, color="grey", lw=0.6)
ax.axhline(7.5, color="grey", lw=0.4); ax.axhline(-0.5, color="grey", lw=0.4)
ax.set_xlim(0.5, 1.0); ax.set_ylim(-1.6, n + 1.0)
ax.set_xlabel("External AUC [95% CI]")
ax.plot([], [], "o-", color=SKY, label="30 s"); ax.plot([], [], "s-", color=VERM, label="240 s")
ax.legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
fig.text(0.98, -0.04, "* control subsets not age-matched (age-only AUC 0.61-0.64): descriptive only", fontsize=5.6, ha="right", va="top")
save(fig, "FigE_sensitivity")

# ---------------------------------------------------------------- domain shift
blocks = ["B", "S", "K", "W", "I", "SC", "K2", "X", "D"]
med = [0.191, 0.139, 0.244, 0.038, 0.094, 0.212, 0.242, 0.306, 0.112]
p90 = [0.640, 0.402, 0.656, 0.095, 0.323, 0.599, 0.681, 0.831, 0.501]
gt1 = [0.028, 0.000, 0.033, 0.000, 0.000, 0.022, 0.040, 0.035, 0.020]
bands = ["delta", "theta", "alpha", "beta", "gamma"]
coh_ds = [0.260, 0.276, 0.321, 0.228, 0.210]; coh_ca = [0.245, 0.261, 0.299, 0.231, 0.192]
feat = ["O1 alpha rel. power", "Fz theta rel. power", "Pz aperiodic exponent", "O1-O2 alpha coherence"]
f_ds = [0.354, 0.177, 1.412, 0.539]; f_ca = [0.380, 0.197, 1.496, 0.329]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [1.3, 1, 1.1]})
a = axs[0]; xb = np.arange(len(blocks))
a.bar(xb - 0.2, med, 0.4, color=BLUE, label="median |shift|")
a.bar(xb + 0.2, p90, 0.4, color=SKY, label="90th percentile")
for i, g in enumerate(gt1):
    a.text(i, max(med[i], p90[i]) + 0.02, f"{100*g:.0f}%", ha="center", fontsize=5.2)
a.axhline(1, color="grey", lw=0.6, ls="--")
a.set_xticks(xb, blocks); a.set_ylabel("|median shift| / IQR of ds004504"); a.set_ylim(0, 1.1)
a.legend(fontsize=5.4, frameon=False, loc="upper left"); tag(a, "a")
b = axs[1]; xb2 = np.arange(5)
b.bar(xb2 - 0.2, coh_ds, 0.4, color=BLUE, label="ds004504"); b.bar(xb2 + 0.2, coh_ca, 0.4, color=VERM, label="CAUEEG")
b.set_xticks(xb2, ["δ", "θ", "α", "β", "γ"]); b.set_ylabel("Mean coherence, 171 pairs"); b.set_ylim(0, 0.4)
b.legend(fontsize=5.4, frameon=False, loc="upper right"); tag(b, "b")
c = axs[2]; yf = np.arange(4)[::-1]
rel = np.array(f_ca) / np.array(f_ds)
c.barh(yf, rel, color=[GREEN, GREEN, GREEN, VERM], height=0.55)
c.axvline(1, color="black", lw=0.7)
for y, r, a1, b1 in zip(yf, rel, f_ds, f_ca):
    c.text(r + 0.02, y, f"{b1:.3f} vs {a1:.3f}", va="center", fontsize=5.4)
c.set_yticks(yf, feat, fontsize=6); c.set_xlim(0, 1.6); c.set_xlabel("CAUEEG / ds004504 median"); tag(c, "c")
fig.tight_layout(w_pad=1.0)
save(fig, "FigE_shift")
print("ok")
