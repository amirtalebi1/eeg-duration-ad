"""Additional EEG features, declared before the v3 run.

Computed on common-average-referenced 30-s segments:
  * |imaginary coherency| (iCoh), 5 bands, 4-s epochs
  * magnitude-squared coherence in 8 sub-bands, 4-s epochs
  * magnitude-squared coherence, 5 bands, 2-s epochs
  * permutation entropy (two delays) and Higuchi fractal dimension per channel
plus region-pair and node-strength summaries derived from pairwise connectivity.
Signals are expected in volts and converted to microvolts internally.
"""

from math import factorial

import numpy as np
import pandas as pd
from scipy.signal import decimate, get_window

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 45)}
SUBBANDS = {"delta1": (1, 2), "delta2": (2, 4), "theta1": (4, 6), "theta2": (6, 8),
            "alpha1": (8, 10), "alpha2": (10, 13), "beta1": (13, 20), "beta2": (20, 30)}
FMIN, FMAX = 1.0, 45.0

REGIONS = {
    "F": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"],
    "C": ["C3", "C4", "Cz"],
    "T": ["T3", "T4", "T5", "T6"],
    "P": ["P3", "P4", "Pz"],
    "O": ["O1", "O2"],
}
REGION_ORDER = ["F", "C", "T", "P", "O"]

RECORD_KEYS = ["subject", "diagnosis", "label", "segment_duration_sec",
               "segment_index", "start_sec", "stop_sec"]


# ---------------------------------------------------------------- Connectivity
def _band_mask(freqs, low, high, inclusive_high):
    mask = (freqs >= low) & ((freqs <= high) if inclusive_high else (freqs < high))
    if not mask.any():
        raise ValueError(f"No frequency bins in [{low}, {high}).")
    return mask


def _spectra(segment_uv, sfreq, epoch_sec, overlap=0.5):
    n_channels, n_samples = segment_uv.shape
    epoch_len = int(round(epoch_sec * sfreq))
    step = int(round(epoch_len * (1 - overlap)))
    starts = np.arange(0, n_samples - epoch_len + 1, step)
    if len(starts) < 4:
        raise ValueError("Segment too short for connectivity estimation.")
    epochs = np.stack([segment_uv[:, s:s + epoch_len] for s in starts])
    epochs = epochs - epochs.mean(axis=2, keepdims=True)
    spectra = np.fft.rfft(epochs * get_window("hann", epoch_len), axis=2)
    freqs = np.fft.rfftfreq(epoch_len, 1.0 / sfreq)
    keep = (freqs >= FMIN) & (freqs <= FMAX)
    return spectra[:, :, keep], freqs[keep]


def connectivity_measures(segment_volts, channel_names, sfreq, epoch_sec):
    """Pair names, frequencies, magnitude-squared coherence and |Im(coherency)|."""
    segment = np.asarray(segment_volts, dtype=np.float64) * 1e6
    if segment.ndim != 2 or segment.shape[0] != len(channel_names):
        raise ValueError("Segment must have shape (n_channels, n_samples).")
    if not np.isfinite(segment).all():
        raise ValueError("Segment contains non-finite values.")

    X, freqs = _spectra(segment, sfreq, epoch_sec)
    iu, ju = np.triu_indices(X.shape[1], k=1)
    cross = X[:, iu, :] * np.conj(X[:, ju, :])                 # (E, P, F)
    auto = (np.abs(X) ** 2).mean(axis=0)                        # (C, F)
    coherency = cross.mean(axis=0) / np.sqrt(auto[iu, :] * auto[ju, :])
    pairs = [f"{channel_names[i]}-{channel_names[j]}" for i, j in zip(iu, ju)]
    return pairs, freqs, np.abs(coherency) ** 2, np.abs(coherency.imag)


def _band_average(values, freqs, bands, last_inclusive):
    items = list(bands.items())
    out = {}
    for k, (name, (low, high)) in enumerate(items):
        mask = _band_mask(freqs, low, high, last_inclusive and k == len(items) - 1)
        out[name] = values[:, mask].mean(axis=1)
    return out


def extract_connectivity_extra(segment_volts, channel_names, sfreq):
    """iCoh (5 bands), sub-band coherence (8) and 2-s-epoch coherence (5 bands)."""
    vector = {}
    pairs, f4, msc4, icoh4 = connectivity_measures(segment_volts, channel_names, sfreq, 4.0)
    for band, vals in _band_average(icoh4, f4, BANDS, True).items():
        for pair, v in zip(pairs, vals):
            vector[f"{pair}_{band}_icoh"] = float(v)
    for band, vals in _band_average(msc4, f4, SUBBANDS, False).items():
        for pair, v in zip(pairs, vals):
            vector[f"{pair}_{band}_scoh"] = float(v)
    pairs2, f2, msc2, _ = connectivity_measures(segment_volts, channel_names, sfreq, 2.0)
    for band, vals in _band_average(msc2, f2, BANDS, True).items():
        for pair, v in zip(pairs2, vals):
            vector[f"{pair}_{band}_coh2s"] = float(v)
    return vector


# ---------------------------------------------------------------- Complexity
def permutation_entropy(x, order=5, delay=1):
    """Normalized permutation entropy in [0, 1]."""
    x = np.asarray(x, dtype=float)
    n = len(x) - (order - 1) * delay
    if n < 2:
        raise ValueError("Signal too short.")
    index = np.arange(n)[:, None] + delay * np.arange(order)[None, :]
    patterns = np.argsort(x[index], axis=1, kind="stable")
    codes = (patterns * (order ** np.arange(order))[None, :]).sum(axis=1)
    _, counts = np.unique(codes, return_counts=True)
    p = counts / n
    return float(-(p * np.log(p)).sum() / np.log(factorial(order)))


def higuchi_fd(x, kmax=10):
    """Higuchi fractal dimension (about 1 for smooth, about 2 for white noise)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    ks = np.arange(1, kmax + 1)
    lengths = []
    for k in ks:
        lk = []
        for m in range(k):
            idx = np.arange(m, n, k)
            if len(idx) < 2:
                continue
            diffs = np.abs(np.diff(x[idx])).sum()
            lk.append(diffs * (n - 1) / ((len(idx) - 1) * k) / k)
        lengths.append(np.mean(lk))
    return float(np.polyfit(np.log(1.0 / ks), np.log(lengths), 1)[0])


def extract_complexity(segment_volts, channel_names, sfreq, target_rate=125.0):
    segment = np.asarray(segment_volts, dtype=np.float64) * 1e6
    if not np.isfinite(segment).all():
        raise ValueError("Segment contains non-finite values.")
    q = int(round(sfreq / target_rate))
    if q > 1:
        segment = decimate(segment, q, axis=-1)          # zero-phase, anti-aliased
    vector = {}
    for i, channel in enumerate(channel_names):
        vector[f"{channel}_perm_entropy_d1"] = permutation_entropy(segment[i], 5, 1)
        vector[f"{channel}_perm_entropy_d4"] = permutation_entropy(segment[i], 5, 4)
        vector[f"{channel}_higuchi_fd"] = higuchi_fd(segment[i], 10)
    return vector


# ---------------------------------------------------------------- Derived summaries
def derive_summaries(table, channel_names, bands, measures):
    """Region-pair means and per-channel node strength of pairwise connectivity."""
    region_of = {ch: r for r, chs in REGIONS.items() for ch in chs}
    if set(region_of) != set(channel_names):
        raise ValueError("Channel names do not match the region definition.")
    pairs = [(a, b) for i, a in enumerate(channel_names) for b in channel_names[i + 1:]]

    out = {}
    for measure in measures:
        for band in bands:
            cols = {pair: f"{pair[0]}-{pair[1]}_{band}_{measure}" for pair in pairs}
            groups = {}
            for (a, b), col in cols.items():
                key = tuple(sorted((region_of[a], region_of[b]), key=REGION_ORDER.index))
                groups.setdefault(key, []).append(col)
            if sum(len(v) for v in groups.values()) != len(pairs):
                raise ValueError("Region grouping does not cover all pairs.")
            for (ra, rb), group_cols in groups.items():
                out[f"reg_{ra}{rb}_{band}_{measure}"] = table[group_cols].mean(axis=1)
            for ch in channel_names:
                node_cols = [col for (a, b), col in cols.items() if ch in (a, b)]
                if len(node_cols) != len(channel_names) - 1:
                    raise ValueError("Unexpected number of pairs for a node.")
                out[f"node_{ch}_{band}_{measure}"] = table[node_cols].mean(axis=1)
    return pd.DataFrame(out, index=table.index)


# ---------------------------------------------------------------- Parallel worker
def process_participant(path, records):
    """Extract the new per-segment features for one participant."""
    import mne

    recording = mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
    data = recording.get_data(picks="eeg")
    sfreq = recording.info["sfreq"]
    names = list(recording.ch_names)

    rows = []
    for rec in records:
        start, stop = int(rec["start_sample"]), int(rec["stop_sample"])
        x = data[:, start:stop]
        if x.shape != (len(names), int(round(rec["segment_duration_sec"] * sfreq))):
            raise ValueError("Unexpected segment shape.")
        x_car = x - x.mean(axis=0, keepdims=True)
        row = {k: rec[k] for k in RECORD_KEYS}
        row.update(extract_connectivity_extra(x_car, names, sfreq))
        row.update(extract_complexity(x_car, names, sfreq))
        rows.append(row)
    return names, rows
