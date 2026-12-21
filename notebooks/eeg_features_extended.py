"""Extended EEG features for fixed-length segments.

Per channel (23 features): 8 sub-bands x (log10 power, relative power),
aperiodic exponent and offset, alpha peak frequency and height,
spectral entropy, median and 95 % spectral edge frequency.
Per channel pair (171 pairs, 5 bands): magnitude-squared coherence and
debiased wPLI (1710 features).
Signals are expected in volts and converted to microvolts internally.
"""

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import get_window, welch

SUBBANDS = {
    "delta1": (1, 2), "delta2": (2, 4),
    "theta1": (4, 6), "theta2": (6, 8),
    "alpha1": (8, 10), "alpha2": (10, 13),
    "beta1": (13, 20), "beta2": (20, 30),
}
CONNECTIVITY_BANDS = {
    "delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
    "beta": (13, 30), "gamma": (30, 45),
}
TOTAL_BAND = (1, 45)
APERIODIC_FIT_RANGES = ((2.0, 7.0), (14.0, 40.0))
PEAK_SEARCH_RANGE = (7.0, 13.0)

EXTRA_FEATURE_NAMES = tuple(
    [f"{band}_{kind}" for band in SUBBANDS
     for kind in ("log_power", "relative_power")]
    + ["aperiodic_exponent", "aperiodic_offset",
       "alpha_peak_freq", "alpha_peak_height",
       "spectral_entropy", "sef50", "sef95"]
)


def extract_channel_extra(signal_volts, sfreq, welch_average="mean"):
    """Return the 23 extra spectral features of one EEG channel."""
    x = np.asarray(signal_volts, dtype=np.float64) * 1e6
    if x.ndim != 1 or len(x) < 3:
        raise ValueError("Signal must be a one-dimensional array.")
    if not np.isfinite(x).all():
        raise ValueError("Signal contains non-finite values.")

    freqs, psd = welch(
        x, fs=sfreq, nperseg=min(int(4 * sfreq), len(x)),
        average=welch_average,
    )

    total_mask = (freqs >= TOTAL_BAND[0]) & (freqs <= TOTAL_BAND[1])
    total_power = trapezoid(psd[total_mask], freqs[total_mask])
    if total_power <= 0:
        raise ValueError("Total spectral power must be positive.")

    features = {}
    for name, (low, high) in SUBBANDS.items():
        mask = (freqs >= low) & (freqs <= high)
        band_power = trapezoid(psd[mask], freqs[mask])
        features[f"{name}_log_power"] = np.log10(
            max(band_power, np.finfo(float).tiny)
        )
        features[f"{name}_relative_power"] = band_power / total_power

    # Aperiodic (1/f) fit on log10-log10 PSD, excluding the alpha region.
    fit_mask = np.zeros(len(freqs), dtype=bool)
    for low, high in APERIODIC_FIT_RANGES:
        fit_mask |= (freqs >= low) & (freqs <= high)
    if (psd[fit_mask] <= 0).any():
        raise ValueError("Non-positive PSD values in the aperiodic fit range.")
    slope, intercept = np.polyfit(
        np.log10(freqs[fit_mask]), np.log10(psd[fit_mask]), 1
    )
    features["aperiodic_exponent"] = -slope
    features["aperiodic_offset"] = intercept

    # Alpha peak: largest excess of the PSD over the aperiodic fit.
    peak_mask = (freqs >= PEAK_SEARCH_RANGE[0]) & (freqs <= PEAK_SEARCH_RANGE[1])
    residual = (
        np.log10(psd[peak_mask])
        - (intercept + slope * np.log10(freqs[peak_mask]))
    )
    best = int(np.argmax(residual))
    features["alpha_peak_freq"] = float(freqs[peak_mask][best])
    features["alpha_peak_height"] = float(residual[best])

    # Spectral entropy (normalized to [0, 1]) and spectral edge frequencies.
    band_psd = psd[total_mask]
    band_freqs = freqs[total_mask]
    p = band_psd / band_psd.sum()
    p = p[p > 0]
    features["spectral_entropy"] = float(-np.sum(p * np.log(p)) / np.log(len(band_psd)))

    cumulative = np.cumsum(band_psd)
    cumulative = cumulative / cumulative[-1]
    features["sef50"] = float(band_freqs[np.searchsorted(cumulative, 0.50)])
    features["sef95"] = float(band_freqs[np.searchsorted(cumulative, 0.95)])

    if not np.isfinite(list(features.values())).all():
        raise ValueError("Extracted features contain non-finite values.")
    return features


def extract_segment_extra(segment_volts, channel_names, sfreq, welch_average="mean"):
    """Extra spectral features for all channels of one segment."""
    segment = np.asarray(segment_volts)
    if segment.ndim != 2 or segment.shape[0] != len(channel_names):
        raise ValueError("Segment must have shape (n_channels, n_samples).")
    vector = {}
    for index, channel in enumerate(channel_names):
        extra = extract_channel_extra(segment[index], sfreq, welch_average)
        for name, value in extra.items():
            vector[f"{channel}_{name}"] = value
    return vector


def extract_connectivity(segment_volts, channel_names, sfreq,
                         epoch_sec=4.0, overlap=0.5):
    """Coherence and debiased wPLI for all channel pairs and bands."""
    segment = np.asarray(segment_volts, dtype=np.float64) * 1e6
    n_channels, n_samples = segment.shape
    if n_channels != len(channel_names):
        raise ValueError("Channel names do not match the segment.")
    if not np.isfinite(segment).all():
        raise ValueError("Segment contains non-finite values.")

    epoch_len = int(round(epoch_sec * sfreq))
    step = int(round(epoch_len * (1 - overlap)))
    starts = np.arange(0, n_samples - epoch_len + 1, step)
    if len(starts) < 4:
        raise ValueError("Segment too short for connectivity estimation.")

    epochs = np.stack([segment[:, s:s + epoch_len] for s in starts])
    epochs = epochs - epochs.mean(axis=2, keepdims=True)
    window = get_window("hann", epoch_len)
    spectra = np.fft.rfft(epochs * window, axis=2)          # (E, C, F)
    freqs = np.fft.rfftfreq(epoch_len, 1.0 / sfreq)
    keep = (freqs >= TOTAL_BAND[0]) & (freqs <= TOTAL_BAND[1])
    X = spectra[:, :, keep]
    f = freqs[keep]

    iu, ju = np.triu_indices(n_channels, k=1)
    cross = X[:, iu, :] * np.conj(X[:, ju, :])              # (E, P, F)

    # Debiased squared wPLI (Vinck et al., 2011), per frequency bin.
    imag = cross.imag
    sum_imag = imag.sum(axis=0)
    sum_abs = np.abs(imag).sum(axis=0)
    sum_sq = (imag ** 2).sum(axis=0)
    numerator = sum_imag ** 2 - sum_sq
    denominator = sum_abs ** 2 - sum_sq
        # Treat the imaginary part as zero when it is numerically negligible
    # relative to the cross-spectrum magnitude (avoids dividing rounding noise).
    scale = np.abs(cross).sum(axis=0) ** 2
    valid = denominator > 1e-12 * scale
    wpli = np.divide(numerator, denominator,
                     out=np.zeros_like(numerator), where=valid)

    # Magnitude-squared coherence, per frequency bin.
    auto = (np.abs(X) ** 2).mean(axis=0)                    # (C, F)
    mean_cross = cross.mean(axis=0)                         # (P, F)
    coherence = np.abs(mean_cross) ** 2 / (auto[iu, :] * auto[ju, :])

    pair_names = [f"{channel_names[i]}-{channel_names[j]}" for i, j in zip(iu, ju)]
    band_list = list(CONNECTIVITY_BANDS.items())

    vector = {}
    for measure, values in (("coh", coherence), ("wpli", wpli)):
        for index, (band, (low, high)) in enumerate(band_list):
            last = index == len(band_list) - 1
            mask = (f >= low) & ((f <= high) if last else (f < high))
            band_values = values[:, mask].mean(axis=1)
            for pair, value in zip(pair_names, band_values):
                vector[f"{pair}_{band}_{measure}"] = float(value)
    return vector


def extract_extended_features(segment_volts, channel_names, sfreq,
                              welch_average="mean"):
    """All extended features (437 spectral + 1710 connectivity)."""
    vector = extract_segment_extra(segment_volts, channel_names, sfreq, welch_average)
    vector.update(extract_connectivity(segment_volts, channel_names, sfreq))
    return vector
