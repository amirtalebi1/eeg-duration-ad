"""Window-to-window and split-to-split stability of participant-level predictions."""

import numpy as np

EPS = 1e-4


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def icc1(n, m, ssw):
    """One-way random-effects ICC(1) from per-participant sufficient statistics.

    Last axis = participants. n: measurements per participant, m: their mean,
    ssw: their within-participant sum of squares. Handles unequal n.
    """
    n = np.asarray(n, dtype=float)
    a = n.shape[-1]
    total = n.sum(axis=-1)
    grand = (n * m).sum(axis=-1) / total
    msb = (n * (m - grand[..., None]) ** 2).sum(axis=-1) / (a - 1)
    msw = ssw.sum(axis=-1) / (total - a)
    k0 = (total - (n ** 2).sum(axis=-1) / total) / (a - 1)
    return (msb - msw) / (msb + (k0 - 1) * msw)


def window_arm_stats(W, n_blocks, min_blocks=2):
    """Variation across blocks with the model fixed (one repetition = one model)."""
    eligible = np.where(n_blocks >= min_blocks)[0]
    P, R, T = len(eligible), W.shape[2], W.shape[3]
    m, ssw = np.zeros((R, T, P)), np.zeros((R, T, P))
    sd, cons = np.zeros((R, T, P)), np.zeros((R, T, P))
    for k, i in enumerate(eligible):
        x = W[i, :n_blocks[i]]                       # (blocks, R, T)
        assert not np.isnan(x).any()
        z = logit(x)
        m[..., k] = z.mean(axis=0)
        ssw[..., k] = ((z - z.mean(axis=0)) ** 2).sum(axis=0)
        sd[..., k] = x.std(axis=0, ddof=1)
        frac = (x >= 0.5).mean(axis=0)
        cons[..., k] = np.maximum(frac, 1 - frac)
    return {"eligible": eligible, "n": n_blocks[eligible].astype(float),
            "m": m, "ssw": ssw, "sd": sd, "cons": cons}


def split_arm_stats(W, block_choice):
    """Variation across repetitions (different models) for a fixed block."""
    D, P = block_choice.shape
    R = W.shape[2]
    X = W[np.arange(P)[None, :], block_choice]       # (D, P, R, T)
    assert not np.isnan(X).any()
    Z = logit(X)
    m = Z.mean(axis=2)
    ssw = ((Z - m[:, :, None, :]) ** 2).sum(axis=2)
    sd = X.std(axis=2, ddof=1)
    frac = (X >= 0.5).mean(axis=2)
    cons = np.maximum(frac, 1 - frac)
    to_dtp = lambda a: np.transpose(a, (0, 2, 1))     # (D, T, P)
    return {"n": np.full(P, float(R)), "m": to_dtp(m), "ssw": to_dtp(ssw),
            "sd": to_dtp(sd), "cons": to_dtp(cons)}


def per_participant_boot(values, idx):
    """Mean over resampled participants. values (..., P), idx (B, P') -> (..., B)."""
    return values[..., idx].mean(axis=-1)


def icc_boot(n, m, ssw, idx):
    """ICC(1) for resampled participants: result (..., B)."""
    return icc1(n[idx], m[..., idx], ssw[..., idx])
