"""
Regenerate Fig 5, 7, 20, 27 and 28 with layout fixes only (RUN_TAG: figfix1, 2026-12-20).

Run from the notebooks folder with  %run ../manuscript_figures/fix_figs_5_7_20_27_28.py
(run it (the folder that holds paper_style2.py, paper_style3.py,
paper_fig2.py and project_config.py), e.g. in a new notebook cell:  %run fix_figs_5_7_20_27_28.py

Each figure is the original code, copied unchanged, except for the lines marked  # FIX
  Fig 5  (FigM_preprocessing, section3/make_figs.py): "Our processing ..." label moved from the
         top-right corner (where the arrow comes down) to the top-left corner of the dashed box.
  Fig 7  (Fig01_workflow, fig_schematics.ipynb): the two caption lines of the five lower cards
         moved down, so they no longer sit on the x-axis tick labels of the small charts.
  Fig 20 (Fig07_feature_reliability, fig_results.ipynb): in panels c and d, the number in the
         darkest cell (the -0.31 / -0.33 dark-blue squares) is written in white instead of black.
  Fig 27 (FigE_discrimination, make_figs5.py): legend of panel a moved off the y-axis and data.
  Fig 28 (FigE_calibration, make_figs5.py): legend of panel a moved off the 60-s error bar.
All five are saved at 600 dpi, white background, no margin (pad_inches=0), PNG + PDF.
Existing files are never overwritten.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parents[1] / "outputs" / "figures" / "manuscript" / "revised"  # repository path
OUT.mkdir(parents=True, exist_ok=True)


def save_out(fig, name):
    for ext in ("png", "pdf"):
        p = OUT / f"{name}.{ext}"
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite: {p}  (rename or move the old file first)")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print("saved", OUT / f"{name}.png")


# Same font list the Methods/External figures were drawn with; Arial is added as the Windows
# fallback because it has the same letter widths as Liberation Sans (layout is identical).
SANS = ["Liberation Sans", "Arial", "DejaVu Sans"]

# =============================================================================================
# Fig 7  (Fig01_workflow)  -- from fig_schematics.ipynb, cell 0
# =============================================================================================
import mne
import paper_style3 as ps, paper_fig2 as pf, project_config as cfg

TD = cfg.TABLES_DIR
rd = lambda n: pd.read_csv(TD / f"{n}.csv")
s21, s24, t8, t9 = rd("tableS2_1_by_duration_v3s2"), rd("tableS2_4_per_repeat_auc_v3s2"), rd("table8_stability_v3s2"), rd("table9_calibration_v3s2")
r4, ov, f5, p1, p2, t1 = rd("tableR4_recal_calibration_v3s2"), rd("table_pipeline_overview_v3s1"), rd("tableF5_v3s1_nested_selection_frequency"), rd("tableP1_permutation_null_v3perm"), rd("tableP2_permutation_summary_v3perm"), rd("table1_participant_characteristics")
base = pd.read_csv(cfg.DATA_DIR / "features_247.csv")
b30 = base[base["segment_duration_sec"] == 30].sort_values(["subject", "segment_index"]).reset_index(drop=True)
N2L = "N2_car_coh_subband / xgb"
CT = ["30s", "60s", "120s", "240s"]
mean_rec = float((t1["n"] * t1["recording_min_mean"]).sum() / t1["n"].sum())

root = cfg.DATASET_ROOT
part = pd.read_csv(root / "participants.tsv", sep="\t")
pid = part[part["Group"] == "A"]["participant_id"].iloc[0]
raw = mne.io.read_raw_eeglab(root / "derivatives" / pid / "eeg" / f"{pid}_task-eyesclosed_eeg.set", preload=False, verbose="ERROR")
EEG = raw.get_data(tmin=60, tmax=66) * 1e6
CH = raw.ch_names
FS = 5.2

CAPTION_Y2 = 0.20   # FIX: was 0.33 (top of the two caption lines in the lower cards, as a fraction of card height)


def mini(fig, rect):
    ax = fig.add_axes(rect)
    ax.tick_params(labelsize=4.5, length=1.5, width=0.4, pad=1)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_linewidth(0.4)
    return ax


def lvl(df, metric, arm=None, state=None, label=N2L):
    q = (df["pipeline"] == label) & (df["metric"] == metric) & (df["kind"] == "level")
    if arm is not None: q &= df["arm"] == arm
    if state is not None: q &= df["state"] == state
    d = df[q].set_index("contrast").loc[CT]
    return d["estimate"].to_numpy(), d["lo"].to_numpy(), d["hi"].to_numpy()


def card(bg, x, y, w, h, num, title, color, asp):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.006", mutation_aspect=asp,
                                fc="white", ec="#B5B5B5", lw=0.6, zorder=1))
    bg.plot([x + 0.008], [y + h - 0.034], "o", ms=7, color=color, zorder=3)
    bg.text(x + 0.008, y + h - 0.034, str(num), fontsize=5.5, color="white", ha="center", va="center", fontweight="bold", zorder=4)
    bg.text(x + 0.021, y + h - 0.034, title, fontsize=6.2, fontweight="bold", va="center", ha="left", color="#222222", zorder=4)
    return [x + 0.008, y + 0.40 * h, w - 0.016, 0.44 * h], (x + 0.008, y + 0.36 * h)


def lines(bg, xy, ls, fs=FS):
    bg.text(xy[0], xy[1], "\n".join(ls), fontsize=fs, va="top", ha="left", color="#333333", linespacing=1.35, zorder=4)


def arrow(bg, x0, y0, x1, y1):
    bg.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=5, lw=0.7, color="#7A7A7A", zorder=2))


def fig1(t):
    P = t["palette"]; W_, H_ = pf.DOUBLE, 4.2
    fig = plt.figure(figsize=(W_, H_)); asp = W_ / H_
    bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.axis("off")
    n, g = 5, 0.018; w = (0.98 - (n - 1) * g) / n; xs = [0.01 + i * (w + g) for i in range(n)]
    y1, h1, y2, h2 = 0.53, 0.45, 0.03, 0.36
    cols = [P[0], P[2], P[4], P[1], P[3]]
    titles = ["Data", "Segments and windows", "Features", "Models and nested CV", "Outcomes"]
    texts = [["OpenNeuro ds004504", "36 AD, 29 CN (n = 65)", "19 channels, eyes closed", f"mean recording {mean_rec:.1f} min"],
             ["Non-overlapping 30-s", "segments; 8 = one 240-s block", "Window = first k segments", "k = 1, 2, 4, 8 (30-240 s)"],
             ["Per segment: band power,", "Hjorth, spectral descriptors,", "coherence, sub-band coherence", f"Sets N0-N6: {int(ov['n_features'].min()):,}-{int(ov['n_features'].max()):,} features"],
             ["5 classifiers x 7 feature sets", "= 35 pipelines", "Participant-level 5-fold CV", "inner loop tunes on training data"],
             ["Discrimination: AUC, Brier", "Stability: ICC, SD, agreement", "Calibration: slope, CITL", "(100 random blocks per person)"]]
    for i in range(n):
        ir, tp = card(bg, xs[i], y1, w, h1, i + 1, titles[i], cols[i], asp)
        lines(bg, tp, texts[i])
        if i < n - 1: arrow(bg, xs[i] + w + 0.002, y1 + h1 * 0.62, xs[i + 1] - 0.002, y1 + h1 * 0.62)
        ax = mini(fig, ir)
        if i == 0:
            ax.axis("off"); sel = [c for c in ("Fp1", "F3", "C3", "P3", "O1", "Fz", "Cz", "O2") if c in CH] or CH[:8]
            tt = np.arange(EEG.shape[1]) / 500
            for k, c in enumerate(sel):
                v = EEG[CH.index(c)]; v = (v - v.mean()) / (np.abs(v).max() + 1e-9)
                ax.plot(tt, v * 0.45 + (len(sel) - 1 - k), color=cols[0], lw=0.35); ax.text(-0.05, len(sel) - 1 - k, c, fontsize=3.8, ha="right", va="center")
            ax.plot([4.8, 5.8], [-0.9, -0.9], color="#333333", lw=0.8); ax.text(5.3, -1.3, "1 s", fontsize=3.8, ha="center", va="top"); ax.set_xlim(-0.6, 6.0); ax.set_ylim(-1.8, len(sel))
        elif i == 1:
            ax.axis("off"); ax.set_xlim(0, 24); ax.set_ylim(-3.4, 3.2)
            for b in range(3):
                for s in range(8):
                    k = b * 8 + s
                    ax.add_patch(Rectangle((k + 0.05, 0.4), 0.9, 1.2, fc=P[2], alpha=0.25 if (b + s) % 2 == 0 else 0.4, ec="none"))
                ax.plot([b * 8 + 0.1, b * 8 + 7.9], [2.2, 2.2], color="#555555", lw=0.6)
                ax.text(b * 8 + 4, 2.7, "240-s block", fontsize=3.8, ha="center", va="bottom", color="#444444")
            for j, k in enumerate((1, 2, 4, 8)):
                ax.add_patch(Rectangle((0.05, -0.4 - j * 0.7), k - 0.1, 0.5, fc=t["dur_colors"][j], ec="none"))
                ax.text(k + 0.2, -0.15 - j * 0.7, f"{30 * k} s", fontsize=3.8, va="center")
        elif i == 2:
            ax.axis("off"); cols_b = [c for c in b30.columns if c not in ("subject", "diagnosis", "label", "segment_duration_sec", "segment_index", "start_sec", "stop_sec")]
            M = b30[cols_b].iloc[:28, :56].to_numpy(float); M = (M - M.mean(0)) / (M.std(0) + 1e-9)
            ax.imshow(M.T, aspect="auto", cmap=t["seq"], vmin=-2.5, vmax=2.5); ax.text(0.5, -0.04, "segments", transform=ax.transAxes, fontsize=3.8, ha="center", va="top")
            ax.text(-0.02, 0.5, "features", transform=ax.transAxes, fontsize=3.8, ha="right", va="center", rotation=90)
        elif i == 3:
            sets = list(dict.fromkeys(ov["feature_set"])); mods = [m for m in ("lr", "lda", "xgb", "et", "rf") if m in set(ov["model"])]
            A = np.array([[ov[(ov["feature_set"] == s) & (ov["model"] == m)]["auc_240"].iloc[0] for m in mods] for s in sets])
            ax.imshow(A, cmap=t["seq"], aspect="auto", vmin=0.80, vmax=0.96)
            ax.set_xticks(range(len(mods))); ax.set_xticklabels([m.upper() for m in mods], fontsize=4); ax.set_yticks(range(len(sets))); ax.set_yticklabels([s.split("_")[0] for s in sets], fontsize=4)
            for s_ in ax.spines.values(): s_.set_visible(False)
            jx, jy = mods.index("xgb"), [s.startswith("N2") for s in sets].index(True)
            ax.add_patch(Rectangle((jx - 0.5, jy - 0.5), 1, 1, fill=False, ec="#111111", lw=0.9)); ax.set_title("AUC at 240 s (stage 1)", fontsize=4.2, pad=2)
        else:
            ax.axis("off"); w3 = ir[2] / 3.15
            for k in range(3):
                a2 = mini(fig, [ir[0] + k * (w3 * 1.075) + 0.012, ir[1] + 0.012, w3 - 0.012, ir[3] - 0.03])
                if k == 0:
                    d = s21[s21["pipeline"] == N2L].set_index("duration").loc[["30 s", "60 s", "120 s", "240 s"]]
                    a2.plot(range(4), d["roc_auc"], "o-", color=P[0], ms=2, lw=0.8); a2.fill_between(range(4), d["roc_auc_lo"], d["roc_auc_hi"], color=P[0], alpha=0.15, lw=0); a2.set_title("AUC", fontsize=4.5, pad=1)
                elif k == 1:
                    e, lo, hi = lvl(t8, "icc_logit", arm="window"); a2.plot(range(4), e, "o-", color=P[2], ms=2, lw=0.8); a2.fill_between(range(4), lo, hi, color=P[2], alpha=0.15, lw=0); a2.set_title("Stability (ICC)", fontsize=4.5, pad=1)
                else:
                    e, lo, hi = lvl(t9, "slope", arm="calibration"); a2.plot(range(4), e, "o-", color=P[1], ms=2, lw=0.8); a2.axhline(1, color="#888888", lw=0.4, ls="--"); a2.set_title("Calib. slope", fontsize=4.5, pad=1)
                a2.set_xticks(range(4)); a2.set_xticklabels(["30", "60", "120", "240"], fontsize=3.6); a2.tick_params(axis="y", labelsize=3.6)
    bg.text(0.01, 0.455, "Analyses (participant-level; all exploratory)", fontsize=6.0, fontweight="bold", va="center", color="#222222")
    bg.plot([xs[3] + w / 2, xs[3] + w / 2], [y1, 0.425], color="#7A7A7A", lw=0.7); bg.plot([xs[0] + w / 2, xs[4] + w / 2], [0.425, 0.425], color="#7A7A7A", lw=0.7)
    titles2 = ["Stage 1", "Stage 2", "Permutation test", "Recalibration", "Artifact sensitivity"]
    texts2 = [["Nested selection over", "35 pipelines, 10 repeats"], ["3 finalists,", "50 repeats"], ["100 label shuffles,", "primary pipeline"], ["Fitted inside training", "folds, per duration"], ["79 flagged segments", "removed (train / test)"]]
    cols2 = [P[0], P[2], P[4], P[1], P[3]]
    for i in range(n):
        bg.plot([xs[i] + w / 2] * 2, [y2 + h2, 0.425], color="#7A7A7A", lw=0.7)
        ir, tp = card(bg, xs[i], y2, w, h2, "ABCDE"[i], titles2[i], cols2[i], asp)
        lines(bg, (tp[0], y2 + CAPTION_Y2 * h2), texts2[i])   # FIX: was y2 + 0.33 * h2
        ax = mini(fig, [ir[0], y2 + 0.36 * h2, ir[2], 0.40 * h2])
        if i == 0:
            d = f5.sort_values("times_selected", ascending=False).head(5).iloc[::-1]
            ax.barh(range(len(d)), d["times_selected"], color=P[0], height=0.7); ax.set_yticks(range(len(d))); ax.set_yticklabels([s.split("_")[0] + "/" + s.split(" / ")[-1] if " / " in s else s.split("_")[0] for s in d["pipeline"]], fontsize=3.8)
            ax.set_title("times selected (of 50)", fontsize=4.2, pad=1)
        elif i == 1:
            v = s24[(s24["pipeline"] == N2L) & (s24["duration"] == "240 s")]["auc"].to_numpy(); r = np.random.default_rng(1)
            ax.scatter(r.uniform(-0.3, 0.3, len(v)), v, s=1.8, color=P[2], linewidths=0); ax.set_xticks([]); ax.set_title("AUC per repeat", fontsize=4.2, pad=1)
        elif i == 2:
            ax.hist(p1["auc_pooled"], bins=14, color="#9A9A9A"); ax.axvline(float(p2.iloc[0]["observed_auc_repeat1"]), color=P[4], lw=1.0); ax.set_xlim(0.1, 1.0); ax.set_title("null vs observed", fontsize=4.2, pad=1)
        elif i == 3:
            for st, ls in (("raw", "-"), ("after", "--")):
                e, lo, hi = lvl(t9, "slope", arm="calibration") if st == "raw" else lvl(r4, "slope", state="after")
                ax.plot(range(4), e, ls, marker="o", ms=2, lw=0.8, color=P[1], label=st)
            ax.axhline(1, color="#888888", lw=0.4, ls="--"); ax.set_xticks(range(4)); ax.set_xticklabels(["30", "60", "120", "240"], fontsize=3.6); ax.set_title("slope: raw vs recalibrated", fontsize=4.2, pad=1)
        else:
            ax.bar([0, 1], [34, 45], color=[P[0], P[1]], width=0.6); ax.set_xticks([0, 1]); ax.set_xticklabels(["AD", "CN"], fontsize=4); ax.set_title("flagged segments", fontsize=4.2, pad=1)
    return fig


t = pf.setup("nature")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fig = fig1(t)
ps.finalize_labels(fig)
save_out(fig, "fig7")

# =============================================================================================
# Fig 20  (Fig07_feature_reliability)  -- from fig_results.ipynb, cell 1 (setup) + fig07
# =============================================================================================
m2, m3 = rd("tableM2_family_icc_v3s2"), rd("tableM3_univariate_auc_v3s2")
m2["duration"] = m2["duration"].astype(str)
REG = {"Frontal": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"], "Central": ["C3", "Cz", "C4"],
       "Temporal": ["T3", "T4", "T5", "T6"], "Parietal": ["P3", "Pz", "P4"], "Occipital": ["O1", "O2"]}
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]


def fig07(t):
    fams = [f for f in m2["family"].unique() if f != "ALL"]
    fig = plt.figure(figsize=(pf.DOUBLE, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1])
    ax = fig.add_subplot(gs[0, 0])
    mat = np.array([[m2[(m2["family"] == f) & (m2["duration"] == str(T))]["median_icc"].iloc[0] for T in (30, 60, 120, 240)] for f in fams])
    im = ax.imshow(mat, aspect="auto", cmap=t["seq"], vmin=0.2, vmax=1)
    ax.set_xticks(range(4)); ax.set_xticklabels(["30", "60", "120", "240"]); ax.set_xlabel("Window duration (s)")
    ax.set_yticks(range(len(fams))); ax.set_yticklabels([f.replace("_", " ") for f in fams], fontsize=5.6)
    for i in range(len(fams)):
        for j in range(4):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=5, color="white" if mat[i, j] < 0.62 else "#111111")
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02, label="Median feature ICC"); ps.panel_label(ax, "a", dx=-0.55)
    ax = fig.add_subplot(gs[0, 1])
    ch = m2[m2["duration"] == "240 minus 30"].set_index("family").loc[fams].sort_values("median_icc")
    y_ = np.arange(len(ch))
    ax.errorbar(ch["median_icc"], y_, xerr=[ch["median_icc"] - ch["lo"], ch["hi"] - ch["median_icc"]], fmt="o", color=t["palette"][0], ms=3.2, lw=0.9, capsize=1.4, elinewidth=0.6)
    ax.axvline(0, color="#777777", lw=0.6, ls="--")
    ax.set_yticks(y_); ax.set_yticklabels([f.replace("_", " ") for f in ch.index], fontsize=5.6)
    ax.set_xlabel("Gain in median ICC, 240 s minus 30 s"); ps.panel_label(ax, "b", dx=-0.55)
    m3["region"] = m3["channel"].map({c: r for r, v in REG.items() for c in v})
    for c_, kind in enumerate(("log_power", "relative_power")):
        ax = fig.add_subplot(gs[1, c_])
        M = np.array([[ (m3[(m3["family"] == f"{b}_{kind}") & (m3["region"] == r)]["auc_240s"] - 0.5).mean() for r in REG] for b in BANDS])
        v = max(np.abs(M).max(), 0.05)
        im = ax.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
        ax.set_xticks(range(len(REG))); ax.set_xticklabels(list(REG), fontsize=5.8); ax.set_yticks(range(len(BANDS))); ax.set_yticklabels(BANDS)
        for i in range(len(BANDS)):
            for j in range(len(REG)):
                # FIX: white text only in the darkest cell(s) (|value| >= 90% of the colour-scale end); all others stay black
                ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=5,
                        color="white" if abs(M[i, j]) >= 0.9 * v else "black")
        fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02, label="mean (AUC - 0.5), positive = higher in AD")
        ax.set_xlabel("Region" + (" (log band power, 240 s)" if kind == "log_power" else " (relative band power, 240 s)")); ps.panel_label(ax, "cd"[c_])
    return fig


t = pf.setup("nature")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fig = fig07(t)
ps.finalize_labels(fig)
save_out(fig, "fig20")

# =============================================================================================
# Fig 5  (FigM_preprocessing)  -- from section3/make_figs.py
# =============================================================================================
import paper_style2 as ps2
t = ps2.apply("nature")
plt.rcParams["font.sans-serif"] = SANS
BLUE, VERM, GREEN, PINK, ORANGE, SKY = t["palette"][:6]


def box(ax, x, y, w, h, title, sub, fc, ec, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.018",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=7.2,
            fontweight="bold" if bold else "normal")
    ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=6.2, color="#333333")


def arrow5(ax, x0, y0, x1, y1):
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
    arrow5(ax, a + w, y + h / 2, b, y + h / 2)
ax.add_patch(FancyBboxPatch((0.005, 0.02), 0.99, 0.46, boxstyle="round,pad=0,rounding_size=0.02",
                            fc="white", ec="#9E9E9E", ls="--", lw=0.7))
# FIX: was ax.text(0.985, 0.43, ..., ha="right") -> top-left corner, same position as the label of the upper box
ax.text(0.015, 0.43, "Our processing (all participants, label-free)", fontsize=6.8, color="#4D4D4D",
        ha="left", va="center")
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
    arrow5(ax, a + w, y2 + h / 2, b, y2 + h / 2)
h2top = y2 + h
ax.plot([xs[-1] + w / 2, xs[-1] + w / 2, xs2[0] + w / 2], [y, 0.335, 0.335], color="#4D4D4D", lw=0.8)
arrow5(ax, xs2[0] + w / 2, 0.335, xs2[0] + w / 2, h2top)
save_out(fig, "fig5")

# =============================================================================================
# Fig 27 (FigE_discrimination) and Fig 28 (FigE_calibration)  -- from section3/draft4_sources/make_figs5.py
# =============================================================================================
t = ps2.apply("nature")
plt.rcParams["font.sans-serif"] = SANS
BLUE, VERM, GREEN, PINK, ORANGE, SKY, BLACK = t["palette"]
X = np.arange(4)
DL = ["30 s", "60 s", "120 s", "240 s"]


def tag(ax, s, x=-0.02, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right")


# ---------------------------------------------------------------- Fig 27: discrimination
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
a.set_xticks(X, DL); a.set_ylabel("AUC"); a.set_ylim(0.5, 1.0)
# FIX: was a.legend(fontsize=5.2, frameon=False, loc="lower center", ncol=2, columnspacing=0.8, handlelength=1.6)
# The two-column legend was wider than the panel and ran over the y-axis; one column in the empty lower-left area.
a.legend(fontsize=5.2, frameon=False, loc="lower left", ncol=1, handlelength=1.6)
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
save_out(fig, "fig27")

# ---------------------------------------------------------------- Fig 28: calibration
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
# FIX: was a.legend(fontsize=5.4, frameon=False, loc="upper left")  (the 60-s error bar ran through it)
# Same legend, two columns, in the empty strip at the bottom of the panel.
a.set_ylim(0, 1.8); a.legend(fontsize=5.4, frameon=False, loc="lower center", ncol=2, columnspacing=0.8, handlelength=1.6, borderaxespad=0.3); tag(a, "a")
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
save_out(fig, "fig28")
print("done: fig5, fig7, fig20, fig27, fig28")
