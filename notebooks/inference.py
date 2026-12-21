"""Vectorized metrics and participant-level bootstrap for window predictions."""

import numpy as np
from scipy.stats import rankdata

DURATIONS = (30, 60, 120, 240)
METRIC_NAMES = ("roc_auc", "accuracy", "balanced_accuracy", "sensitivity",
                "specificity", "f1", "brier")


def auc_rank(scores, labels):
    """ROC-AUC along the last axis (ties get average ranks)."""
    labels = np.asarray(labels).astype(int)
    pos = labels == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    ranks = rankdata(scores, axis=-1)
    return (ranks[..., pos].sum(axis=-1) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def metrics_vectorized(scores, labels, threshold=0.5):
    labels = np.asarray(labels).astype(int)
    y = labels == 1
    pred = scores >= threshold
    tp = (pred & y).sum(axis=-1)
    tn = ((~pred) & (~y)).sum(axis=-1)
    fp = (pred & (~y)).sum(axis=-1)
    fn = ((~pred) & y).sum(axis=-1)
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "roc_auc": auc_rank(scores, labels),
        "accuracy": (tp + tn) / len(labels),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "brier": ((scores - labels) ** 2).mean(axis=-1),
    }


def observed(P, labels):
    """Metrics averaged over draws and repetitions: dict metric -> (durations,)."""
    return {k: v.mean(axis=(0, 1)) for k, v in metrics_vectorized(P, labels).items()}


def repetition_sd(P, labels):
    """SD across repetitions of the draw-averaged metric (descriptive only)."""
    return {k: v.mean(axis=0).std(axis=0, ddof=1)
            for k, v in metrics_vectorized(P, labels).items()}


def stratified_indices(labels, n_boot, seed):
    """Participant indices resampled separately within each class."""
    rng = np.random.default_rng(seed)
    pos = np.where(labels == 1)[0]
    neg = np.where(labels == 0)[0]
    return np.concatenate([
        rng.choice(pos, size=(n_boot, len(pos))),
        rng.choice(neg, size=(n_boot, len(neg))),
    ], axis=1)


def bootstrap_pipeline(P, labels, idx):
    """Bootstrap distribution of every metric: dict metric -> (n_boot, durations)."""
    out = {name: [] for name in METRIC_NAMES}
    for sel in idx:
        metrics = metrics_vectorized(P[..., sel], labels[sel])
        for name, value in metrics.items():
            out[name].append(value.mean(axis=(0, 1)))
    return {name: np.array(values) for name, values in out.items()}


def percentile_ci(values, level=95):
    tail = (100 - level) / 2
    return np.percentile(values, [tail, 100 - tail], axis=0)


def trend_slope(values, durations=DURATIONS):
    """Least-squares slope of a metric per doubling of duration (last axis)."""
    x = np.log2(np.asarray(durations, dtype=float))
    xc = x - x.mean()
    centered = values - values.mean(axis=-1, keepdims=True)
    return (centered * xc).sum(axis=-1) / (xc ** 2).sum()


def bootstrap_p_value(samples):
    """Two-sided bootstrap p-value for H0: difference = 0 (percentile method)."""
    d = np.asarray(samples)
    n = len(d)
    p_low = (np.sum(d <= 0) + 1) / (n + 1)
    p_high = (np.sum(d >= 0) + 1) / (n + 1)
    return float(min(1.0, 2 * min(p_low, p_high)))


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def smallest_sufficient_duration(diff_boot, margin, higher_is_better=True,
                                 durations=DURATIONS):
    """Shortest duration whose metric is within `margin` of the 240-s value.

    diff_boot: (n_boot, durations) bootstrap of metric(T) - metric(240).
    Higher-is-better metrics need the lower 95% limit above -margin; lower-is-
    better metrics (Brier) need the upper 95% limit below +margin.
    """
    diff_boot = np.asarray(diff_boot)
    for j, duration in enumerate(durations):
        if higher_is_better:
            ok = np.percentile(diff_boot[:, j], 2.5) > -margin
        else:
            ok = np.percentile(diff_boot[:, j], 97.5) < margin
        if ok:
            return duration
    return None
