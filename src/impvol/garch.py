"""The market model of egarch-x-skewt, the rival of implied volatility in the one-day limits.

    r_t     = mu + s_t z_t,   z_t ~ Hansen's skewed t(nu, lam_t)
    ln s2_t = h_t + c_t
    h_t     = omega + beta h_{t-1} + alpha (w_{t-1} - 1) + gamma sign(z_{t-1}) w_{t-1}
    c_t     = d_gap ln(days since the last close) + d_eia on days of the weekly petroleum report
    lam_t   = 0.9 tanh(atanh(lam / 0.9) + l_trend trend_{t-1})

w is the score of the density, which levels off for extreme shocks, so that one outlier cannot blow up the forecast.
trend is the return of the past 252 sessions over its volatility. Returns are in %. The code is taken over from
https://github.com/piotr-malysz/egarch-x-skewt, closes only; on USO and GLD to 2018 its limits agree within 0.3%.
"""
import math
from functools import cache

import numpy as np
import pandas as pd
import scipy.optimize as opt
import scipy.special as sp
import scipy.stats as stats
from numba import njit
from pandas.tseries import holiday as hol

from .config import ALPHA

LAM_MAX, H_BOUND, MAX_GAP, TREND = 0.9, 10.0, 6, 252
# name: (lower bound, upper bound, starting value)
PARAMS = {
    "mu": (-0.5, 0.5, 0.0), "omega": (-1.0, 1.0, 0.02), "alpha": (-0.1, 0.6, 0.05), "beta": (0.3, 0.999, 0.985),
    "gamma": (-0.4, 0.4, 0.0), "nu": (2.5, 30.0, 7.0), "lam": (-0.85, 0.85, 0.0), "l_trend": (-0.5, 0.5, 0.0),
    "d_gap": (-1.0, 3.0, 0.0), "d_eia": (-1.0, 3.0, 0.0),
}
START = np.array([v[2] for v in PARAMS.values()])
EVOLUTION = {"seed": 42, "maxiter": 1000, "popsize": 15, "tol": 1e-8, "polish": True}


@njit(cache=True)
def _filter(p, r, trend, gap, eia, s2_init):
    """Log densities (T), ln s2 and lam (T + 1); the last elements are the forecast for the session after the data."""
    mu, omega, alpha, beta, gam, nu, lam0, l_trend, d_gap, d_eia = p
    n = r.shape[0]
    ll, ln_s2, lam = np.empty(n), np.empty(n + 1), np.empty(n + 1)
    logc = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(math.pi * (nu - 2.0))
    k = 4.0 * math.exp(logc) * (nu - 2.0) / (nu - 1.0)
    base = math.atanh(lam0 / LAM_MAX)
    h, lam[0] = math.log(s2_init), lam0
    for t in range(n):
        ln_s2[t] = h + d_gap * gap[t] + d_eia * eia[t]
        a = lam[t] * k
        b = math.sqrt(1.0 + 3.0 * lam[t] * lam[t] - a * a)
        z = (r[t] - mu) * math.exp(-0.5 * ln_s2[t])
        side = 1.0 - lam[t] if b * z + a < 0.0 else 1.0 + lam[t]
        y = (b * z + a) / side
        ll[t] = math.log(b) + logc - 0.5 * (nu + 1.0) * math.log1p(y * y / (nu - 2.0)) - 0.5 * ln_s2[t]
        w = (nu + 1.0) * y * b * z / (side * (nu - 2.0 + y * y))
        h = omega + beta * h + alpha * (w - 1.0) + gam * (w if z > 0.0 else -w)
        h = min(max(h, -H_BOUND), H_BOUND)
        lam[t + 1] = LAM_MAX * math.tanh(base + l_trend * trend[t])
    ln_s2[n] = h + d_gap * gap[n] + d_eia * eia[n]
    return ll, ln_s2, lam


def petroleum_report_days(start, end) -> pd.DatetimeIndex:
    """Days of the EIA's Weekly Petroleum Status Report: Wednesday, Thursday in a week that starts with a holiday."""
    monday = pd.date_range(pd.Timestamp(start) - pd.Timedelta(days=7), end, freq="W-MON")
    closed = hol.USFederalHolidayCalendar().holidays(monday[0], pd.Timestamp(end) + pd.Timedelta(days=7))
    moved = np.any([(monday + pd.Timedelta(days=k)).isin(closed) for k in range(3)], axis=0)
    days = pd.DatetimeIndex(monday + pd.to_timedelta(np.where(moved, 3, 2), unit="D"))
    return days[(days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))]


def inputs(r: pd.Series, petroleum: bool) -> tuple:
    """Arrays for the filter; the calendar has one element more than the returns, zero for the unknown next session."""
    past = r.rolling(TREND, min_periods=TREND)
    trend = (past.sum() / (past.std() * math.sqrt(TREND))).fillna(0.0).clip(-3, 3)
    gap = np.log(r.index.to_series().diff().dt.days.fillna(1).clip(1, MAX_GAP)).to_numpy()
    eia = np.zeros(len(r))
    if petroleum:
        position = r.index.searchsorted(petroleum_report_days(r.index[0], r.index[-1]))
        eia[position] = 1.0  # a report on a holiday counts for the next session
    x = r.to_numpy(float)
    return x, trend.to_numpy(float), np.append(gap, 0.0), np.append(eia, 0.0), float(np.mean(x[:250] ** 2))


def _nll(free, data, used):
    p = START.copy()
    p[used] = free
    value = _filter(p, *data)[0].sum()
    return -value if np.isfinite(value) else 1e10


def fit(data: tuple, start: np.ndarray | None = None) -> np.ndarray:
    """Maximum likelihood: a global search without the calendar and a local one with it; later only the local one."""
    bounds = np.array([v[:2] for v in PARAMS.values()])
    core = np.arange(len(PARAMS)) < 8
    used = np.append(core[:8], [bool(data[2][:-1].any()), bool(data[3][:-1].any())])
    if start is None:
        start = START.copy()
        start[core] = opt.differential_evolution(_nll, bounds=bounds[core], args=(data, core), **EVOLUTION).x
        starts = [start]
    else:
        starts = [start, START]
    best = min((opt.minimize(_nll, np.clip(q[used], *bounds[used].T), args=(data, used), method="L-BFGS-B",
                             bounds=bounds[used]) for q in starts), key=lambda res: res.fun)
    p = START.copy()
    p[used] = best.x
    return p


def walk_forward(r: pd.Series, petroleum: bool, first_year: int) -> pd.DataFrame:
    """One-day-ahead variance, nu, lam and mu, parameters re-estimated every January on all past returns."""
    x, trend, gap, eia, s2_init = inputs(r, petroleum)
    parts, p = [], None
    for year in range(first_year, r.index[-1].year + 1):
        n = int((r.index < f"{year}-01-01").sum())
        stop = int((r.index < f"{year + 1}-01-01").sum())
        if stop == n:
            continue
        p = fit((x[:n], trend[:n], gap[: n + 1], eia[: n + 1], s2_init), p)
        _, ln_s2, lam = _filter(p, x[:stop], trend[:stop], gap[: stop + 1], eia[: stop + 1], s2_init)
        parts.append(pd.DataFrame({"s2": np.exp(ln_s2[n:stop]), "nu": p[5], "lam": lam[n:stop], "mu": p[0]},
                                  index=r.index[n:stop]))
    return pd.concat(parts)


def skewt_ppf(q, nu: float, lam):
    """Quantiles of Hansen's skewed t."""
    lam = np.asarray(lam, float)
    c = math.exp(sp.gammaln(0.5 * (nu + 1)) - sp.gammaln(0.5 * nu)) / math.sqrt(math.pi * (nu - 2))
    a = 4 * lam * c * (nu - 2) / (nu - 1)
    b = np.sqrt(1 + 3 * lam**2 - a**2)
    scale = math.sqrt((nu - 2) / nu)
    left = q < 0.5 * (1 - lam)
    q_left = np.where(left, q / (1 - lam), 0.5)
    q_right = np.where(left, 0.5, 0.5 + (q - 0.5 * (1 - lam)) / (1 + lam))
    y = np.where(left, (1 - lam) * stats.t.ppf(q_left, nu), (1 + lam) * stats.t.ppf(q_right, nu)) * scale
    return (y - a) / b


@cache
def _multiples(nu: float, side: int):
    """VaR and expected shortfall in volatilities on a grid of lam."""
    grid = np.linspace(-0.895, 0.895, 321)
    q = ALPHA * (np.arange(400) + 0.5) / 400
    tail = skewt_ppf(q[:, None], nu, side * grid[None, :])
    return grid, -skewt_ppf(ALPHA, nu, side * grid), -tail.mean(axis=0)


def tails(f: pd.DataFrame, side: int) -> pd.DataFrame:
    """VaR and expected shortfall (positive, in % of the position) of a long (1) or a short (-1) from the forecasts."""
    v, e = np.empty(len(f)), np.empty(len(f))
    for nu in f["nu"].unique():
        m = (f["nu"] == nu).to_numpy()
        grid, gv, ge = _multiples(float(nu), side)
        v[m], e[m] = np.interp(f["lam"][m], grid, gv), np.interp(f["lam"][m], grid, ge)
    s, mu = np.sqrt(f["s2"].to_numpy()), side * f["mu"].to_numpy()
    return pd.DataFrame({"v": v * s - mu, "e": e * s - mu}, index=f.index)
