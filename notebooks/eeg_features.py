"""Per-channel and per-segment EEG feature extraction used in the study.

Each channel yields 13 features:
    5 bands x (log10 absolute power, relative power) + 3 Hjorth parameters.
Signals are expected in volts and are converted to microvolts internally.
"""

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import welch

FREQUENCY_BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),
}
TOTAL_BAND = (1, 45)

FEATURE_NAMES = tuple(
    [f"{band}_{kind}" for band in FREQUENCY_BANDS
     for kind in ("log_power", "relative_power")]
    + ["hjorth_activity", "hjorth_mobility", "hjorth_complexity"]
)


def extract_channel_features(signal_volts, sfreq, welch_average="mean"):
    """Return the 13 features of one EEG channel as an ordered dict."""
    signal_uv = np.asarray(signal_volts, dtype=np.float64) * 1e6

    if signal_uv.ndim != 1 or len(signal_uv) < 3:
        raise ValueError("Signal must be a one-dimensional array.")
    if not np.isfinite(signal_uv).all():
        raise ValueError("Signal contains non-finite values.")

    # Welch PSD: 4-s Hann windows, 50 % overlap, constant detrend.
    freqs, psd = welch(
        signal_uv,
        fs=sfreq,
        nperseg=min(int(4 * sfreq), len(signal_uv)),
        average=welch_average,
    )

    total_mask = (freqs >= TOTAL_BAND[0]) & (freqs <= TOTAL_BAND[1])
    total_power = trapezoid(psd[total_mask], freqs[total_mask])
    if total_power <= 0:
        raise ValueError("Total spectral power must be positive.")

    features = {}
    for band, (low, high) in FREQUENCY_BANDS.items():
        mask = (freqs >= low) & (freqs <= high)
        band_power = trapezoid(psd[mask], freqs[mask])
        features[f"{band}_log_power"] = np.log10(
            max(band_power, np.finfo(float).tiny)
        )
        features[f"{band}_relative_power"] = band_power / total_power

    # Hjorth parameters with time-based derivatives (per second).
    dt = 1.0 / sfreq
    first = np.gradient(signal_uv, dt)
    second = np.gradient(first, dt)

    activity = np.var(signal_uv)
    first_var = np.var(first)
    second_var = np.var(second)
    if activity <= 0 or first_var <= 0 or second_var <= 0:
        raise ValueError("Cannot compute Hjorth parameters (flat signal).")

    mobility = np.sqrt(first_var / activity)
    complexity = np.sqrt(second_var / first_var) / mobility

    features["hjorth_activity"] = activity
    features["hjorth_mobility"] = mobility
    features["hjorth_complexity"] = complexity

    if not np.isfinite(list(features.values())).all():
        raise ValueError("Extracted features contain non-finite values.")
    return features


def extract_segment_features(segment, channel_names, sfreq, welch_average="mean"):
    """Return all features of one (n_channels, n_samples) segment."""
    segment = np.asarray(segment)
    if segment.ndim != 2 or segment.shape[0] != len(channel_names):
        raise ValueError("Segment must have shape (n_channels, n_samples).")

    vector = {}
    for index, channel in enumerate(channel_names):
        channel_features = extract_channel_features(
            segment[index], sfreq, welch_average=welch_average
        )
        for name, value in channel_features.items():
            vector[f"{channel}_{name}"] = value
    return vector
