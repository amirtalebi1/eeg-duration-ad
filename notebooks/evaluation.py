"""Window construction and participant-level evaluation."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score

SEGMENTS_PER_BLOCK = 8          # 240 s / 30 s
WINDOW_SEGMENTS = (1, 2, 4, 8)  # 30, 60, 120, 240 s
METRICS = ["accuracy", "balanced_accuracy", "sensitivity", "specificity",
           "f1", "roc_auc", "brier"]


def binary_metrics(y, p, threshold=0.5):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    tp = np.sum((pred == 1) & (y == 1))
    tn = np.sum((pred == 0) & (y == 0))
    fn = np.sum((pred == 0) & (y == 1))
    fp = np.sum((pred == 1) & (y == 0))
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, p),
    }


def window_predictions(predictions, window_segments=WINDOW_SEGMENTS):
    """Participant-level predictions for nested windows.

    Every complete 240-s block of a participant yields windows made of its
    first k 30-s segments (k = 1, 2, 4, 8); the window prediction is the mean
    of the segment probabilities.
    """
    frame = predictions.copy()
    frame["position"] = frame["segment_index"] % SEGMENTS_PER_BLOCK
    complete = frame.groupby(["repeat", "subject", "block"])["position"].transform("nunique")
    frame = frame[complete == SEGMENTS_PER_BLOCK]

    pieces = []
    for k in window_segments:
        subset = frame[frame["position"] < k]
        agg = (subset.groupby(["repeat", "subject", "block"], as_index=False)
               .agg(label=("label", "first"), p_ad=("p_ad", "mean")))
        agg["duration_sec"] = 30 * k
        pieces.append(agg)
    return pd.concat(pieces, ignore_index=True)


def full_recording_predictions(predictions):
    """Mean probability over all 30-s segments of each participant."""
    return (predictions.groupby(["repeat", "subject"], as_index=False)
            .agg(label=("label", "first"), p_ad=("p_ad", "mean")))


def evaluate_draws(window_df, n_draws=20, seed=42):
    """Each draw gives every participant one randomly chosen complete block;
    metrics are computed per repetition, draw and duration."""
    rng = np.random.default_rng(seed)
    block_lists = (window_df[["subject", "block"]].drop_duplicates()
                   .groupby("subject")["block"].apply(lambda s: np.sort(s.unique())).to_dict())
    subjects = sorted(block_lists)

    records = []
    for draw in range(1, n_draws + 1):
        chosen = pd.DataFrame({
            "subject": subjects,
            "block": [int(rng.choice(block_lists[s])) for s in subjects],
        })
        selected = window_df.merge(chosen, on=["subject", "block"], how="inner")
        for (repeat, duration), group in selected.groupby(["repeat", "duration_sec"]):
            assert group["subject"].nunique() == len(group) == len(subjects)
            row = binary_metrics(group["label"], group["p_ad"])
            row.update(repeat=repeat, draw=draw, duration_sec=duration)
            records.append(row)
    return pd.DataFrame(records)


def evaluate_full(full_df):
    records = []
    for repeat, group in full_df.groupby("repeat"):
        row = binary_metrics(group["label"], group["p_ad"])
        row["repeat"] = repeat
        records.append(row)
    return pd.DataFrame(records)


def summarize(metrics_df):
    """Average draws within each repetition, then mean/SD across repetitions."""
    per_repeat = metrics_df.groupby(["duration_sec", "repeat"])[METRICS].mean().reset_index()
    summary = per_repeat.groupby("duration_sec")[METRICS].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    return per_repeat, summary.reset_index()
