"""Batched, robust logistic recalibration (slope and calibration-in-the-large).

Newton-Raphson with backtracking line search: every accepted step increases the
log-likelihood, so saturated probabilities cannot make the iteration diverge.
Fits that do not converge (e.g. perfect separation) return NaN.
"""
import warnings

import numpy as np
from scipy.special import expit

EPS = 1e-4
MAX_ITER = 40
N_HALVINGS = 12


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _loglik(a, b, x, y):
    z = a[..., None] + b[..., None] * x
    return (y * z - np.logaddexp(0.0, z)).sum(axis=-1)


def fit_calibration(x, y, tol=1e-6):
    """Fit y ~ intercept + slope * x, batched over the leading axes of x."""
    x = np.asarray(x, dtype=float)
    y = np.broadcast_to(np.asarray(y, dtype=float), x.shape)
    a = np.zeros(x.shape[:-1])
    b = np.ones(x.shape[:-1])

    with np.errstate(all="ignore"):
        ll = _loglik(a, b, x, y)
        for _ in range(MAX_ITER):
            p = expit(a[..., None] + b[..., None] * x)
            w = p * (1 - p)
            r = y - p
            g0, g1 = r.sum(-1), (r * x).sum(-1)
            converged = (np.abs(g0) < tol) & (np.abs(g1) < tol)
            if converged.all():
                break
            h00, h01, h11 = w.sum(-1), (w * x).sum(-1), (w * x * x).sum(-1)
            det = h00 * h11 - h01 ** 2
            da = (h11 * g0 - h01 * g1) / det
            db = (h00 * g1 - h01 * g0) / det

            step = np.ones(a.shape)
            done = converged.copy()
            a_next, b_next = a.copy(), b.copy()
            for _ in range(N_HALVINGS):
                a_try, b_try = a + step * da, b + step * db
                ll_try = _loglik(a_try, b_try, x, y)
                good = np.isfinite(ll_try) & (ll_try >= ll) & ~done
                a_next = np.where(good, a_try, a_next)
                b_next = np.where(good, b_try, b_next)
                ll = np.where(good, ll_try, ll)
                done = done | good
                if done.all():
                    break
                step = np.where(done, step, step / 2)
            a, b = a_next, b_next

        p = expit(a[..., None] + b[..., None] * x)
        g0, g1 = (y - p).sum(-1), ((y - p) * x).sum(-1)
        ok = ((np.abs(g0) < 1e-5) & (np.abs(g1) < 1e-5) & (np.abs(b) < 50)
              & np.isfinite(a) & np.isfinite(b))
    return np.where(ok, a, np.nan), np.where(ok, b, np.nan)


def fit_citl(x, y, tol=1e-6):
    """Calibration-in-the-large: intercept with the slope fixed at 1."""
    x = np.asarray(x, dtype=float)
    y = np.broadcast_to(np.asarray(y, dtype=float), x.shape)
    a = np.zeros(x.shape[:-1])
    one = np.ones(a.shape)

    with np.errstate(all="ignore"):
        ll = _loglik(a, one, x, y)
        for _ in range(MAX_ITER):
            p = expit(a[..., None] + x)
            g = (y - p).sum(-1)
            converged = np.abs(g) < tol
            if converged.all():
                break
            h = (p * (1 - p)).sum(-1)
            da = g / h

            step = np.ones(a.shape)
            done = converged.copy()
            a_next = a.copy()
            for _ in range(N_HALVINGS):
                a_try = a + step * da
                ll_try = _loglik(a_try, one, x, y)
                good = np.isfinite(ll_try) & (ll_try >= ll) & ~done
                a_next = np.where(good, a_try, a_next)
                ll = np.where(good, ll_try, ll)
                done = done | good
                if done.all():
                    break
                step = np.where(done, step, step / 2)
            a = a_next

        p = expit(a[..., None] + x)
        ok = (np.abs((y - p).sum(-1)) < 1e-5) & np.isfinite(a)
    return np.where(ok, a, np.nan)


def reliability_bins(p, y, edges=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)):
    """Mean predicted probability, observed AD fraction and count per bin."""
    p = np.asarray(p, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    which = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    rows = []
    for k in range(len(edges) - 1):
        sel = which == k
        rows.append((p[sel].mean() if sel.any() else np.nan,
                     y[sel].mean() if sel.any() else np.nan, int(sel.sum())))
    return rows

def bootstrap_chunk(Z, y, idx):
    """Slope and CITL for a chunk of participant resamples, averaged over draws and repetitions."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, b = fit_calibration(Z[..., idx], y[idx])
        c = fit_citl(Z[..., idx], y[idx])
        return np.nanmean(b, axis=(0, 1)), np.nanmean(c, axis=(0, 1))
