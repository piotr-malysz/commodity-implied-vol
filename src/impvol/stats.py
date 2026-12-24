"""Tests and intervals: Diebold-Mariano, Holm, block bootstrap, coverage, and the joint loss of VaR and shortfall."""
import math

import numpy as np
import pandas as pd
from scipy import stats

from .config import BLOCK, DRAWS, SEED, Sample


def windows(index: pd.DatetimeIndex, horizon: int, sample: Sample, episodes: bool = True) -> np.ndarray:
    """True for each day whose next ``horizon`` sessions all lie in the sample.

    ``episodes=False`` also drops the days whose window touches one of the sample's extreme episodes."""
    n = len(index)
    first, last = np.arange(n) + 1, np.arange(n) + horizon
    inside = last < n
    begin, end = index[np.minimum(first, n - 1)], index[np.minimum(last, n - 1)]
    keep = inside & (begin >= pd.Timestamp(sample.start)) & (end <= pd.Timestamp(sample.end))
    if not episodes:
        for a, b in sample.episodes:
            keep &= ~((begin <= pd.Timestamp(b)) & (end >= pd.Timestamp(a)))
    return keep


def diebold_mariano(loss_a, loss_b, lags: int) -> tuple[float, float]:
    """Diebold-Mariano t-statistic of mean(loss_a - loss_b) with a Newey-West variance, and its two-sided p-value.

    Positive t: model a has the larger loss. Use lags >= horizon - 1, because forecasts of overlapping
    multi-day targets have autocorrelated errors."""
    d = (pd.Series(loss_a) - pd.Series(loss_b)).dropna().to_numpy(float)
    n = len(d)
    u = d - d.mean()
    var = u @ u / n
    for k in range(1, lags + 1):
        var += 2.0 * (1.0 - k / (lags + 1.0)) * (u[k:] @ u[:-k]) / n
    t = float(d.mean() / np.sqrt(var / n))
    return t, float(2.0 * stats.norm.sf(abs(t)))


def p_better(t: float) -> float:
    """One-sided p-value of a loss difference: small when the first model has the smaller loss."""
    return float(stats.norm.cdf(t))


def holm(p) -> np.ndarray:
    """Holm's adjusted p-values, in the order given."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(adjusted, 1.0)
    return out


def block_indices(n: int, block: int = BLOCK, draws: int = DRAWS, seed: int = SEED) -> np.ndarray:
    """Circular block bootstrap: ``draws`` rows of ``n`` positions."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, (draws, math.ceil(n / block)))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]


def bootstrap(statistic, *arrays, block: int = BLOCK, draws: int = DRAWS, seed: int = SEED) -> np.ndarray:
    """Draws of ``statistic``; the arrays are resampled together and each call sees one draw."""
    arrays = [np.asarray(a, float) for a in arrays]
    return np.array([statistic(*(a[i] for a in arrays)) for i in block_indices(len(arrays[0]), block, draws, seed)])


def interval(x, level: float = 0.90) -> tuple[float, float]:
    """Percentile interval."""
    lo, hi = np.quantile(x, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def mean_interval(x, block: int = BLOCK, level: float = 0.90) -> tuple[float, float]:
    """Block bootstrap interval of a mean."""
    return interval(bootstrap(np.mean, x, block=block), level)


def kupiec(hits, a: float) -> tuple[float, float]:
    """Breach rate and the p-value of Kupiec's (1995) test that breaches occur with probability ``a``."""
    n, x = len(hits), int(np.sum(hits))
    rate = x / n
    ll0 = (n - x) * math.log(1 - a) + x * math.log(a)
    ll1 = (n - x) * math.log(1 - rate) + x * math.log(rate) if 0 < x < n else 0.0
    return rate, float(stats.chi2.sf(max(-2 * (ll0 - ll1), 0.0), 1))


def fz0(x, v, e, alpha: float):
    """Joint loss of a VaR and expected shortfall forecast (Fissler and Ziegel 2016; Patton, Ziegel and Chen 2019).

    ``x`` is the P&L, ``v`` and ``e`` the quantile and the expected shortfall, both negative. Lower is better."""
    return -np.where(x <= v, v - x, 0.0) / (alpha * e) + v / e + np.log(-e) - 1.0
