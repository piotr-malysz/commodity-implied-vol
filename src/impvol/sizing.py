"""H4: does sizing positions by implied volatility keep a book closer to its risk target than the 60-day rule?

Two books of the funds whose variance the index helps to forecast, long-only and trend (the sign of the past year's
return). On the last session of each week every position is set to

    w_i = s_i * target / sigma_i / N

with sigma from the forecast under test and N the number of funds in the book. The index overstates volatility on
average, so it is scaled by what followed it in the past.
"""
import math

import numpy as np
import pandas as pd

from .config import ANNUALIZATION, BOOK, COST, HALFLIFE, LOOKBACK, MAIN, MIN_TRAIN, MONTH, TARGET, Sample
from .stats import bootstrap, interval

RULE, IMPLIED, HAR, BOTH = "60-day rule", "implied", "HAR", "HAR + implied"
BLOCK_MONTHS = 6  # for the bootstrap over months


def scaled_index(res: pd.DataFrame) -> pd.Series:
    """The index as a daily variance, times the past ratio of realized to implied variance.

    The ratio at a day uses only windows of 21 sessions that have ended by then."""
    implied = (res["vix"] / 100) ** 2 / ANNUALIZATION
    followed = (res["r_cc"] ** 2).rolling(MONTH).mean()  # variance of the 21 sessions that end today
    earlier = implied.shift(MONTH)
    pair = pd.DataFrame({"followed": followed, "implied": earlier}).dropna().expanding(MIN_TRAIN).sum()
    return implied * (pair["followed"] / pair["implied"]).reindex(implied.index).ffill()


def variances(results: dict, forecasts: dict, horizon: int = 5) -> dict[str, pd.DataFrame]:
    """Daily variance forecasts of the book's funds, by model."""
    out = {RULE: {}, IMPLIED: {}, HAR: {}, BOTH: {}}
    for t in BOOK:
        res = results[t]
        out[RULE][t] = (res["r_cc"] ** 2).ewm(halflife=HALFLIFE, min_periods=HALFLIFE).mean()
        out[IMPLIED][t] = scaled_index(res)
        out[HAR][t] = forecasts[t, horizon][HAR]
        out[BOTH][t] = forecasts[t, horizon][BOTH]
    return {m: pd.DataFrame(v) for m, v in out.items()}


def books(results: dict, forecasts: dict) -> dict[tuple[str, str], pd.DataFrame]:
    """Daily net return, turnover and the weights of each book and model; all models trade the same funds and days."""
    r = pd.DataFrame({t: results[t]["r_cc"] for t in BOOK})
    simple = np.expm1(r).fillna(0.0)
    trend = np.sign(r.rolling(LOOKBACK).sum())
    s2 = {m: v.reindex(r.index).ffill(limit=5) for m, v in variances(results, forecasts).items()}
    ready = trend.notna() & np.logical_and.reduce([v.notna() for v in s2.values()])
    ready &= ready[list(MAIN)].all(axis=1).to_numpy()[:, None]  # no book before both main funds are in
    n = ready.sum(axis=1).replace(0, np.nan)
    week = r.index.to_period("W-FRI")
    last = pd.Series(np.append(week[1:] != week[:-1], False), r.index)  # the data may end in the middle of a week
    out = {}
    for model, v in s2.items():
        for book, sign in (("long-only", 1.0), ("trend", trend)):
            w = (sign * TARGET / np.sqrt(ANNUALIZATION * v)).where(ready).div(n, axis=0)
            w = w.fillna(0.0).where(last).ffill().fillna(0.0)
            traded = w.diff().abs().sum(axis=1)
            held = w.shift(1).fillna(0.0)
            net = (held * simple).sum(axis=1) - COST * traded.shift(1).fillna(0.0)
            out[book, model] = pd.DataFrame({"ret": net, "traded": traded})[held.abs().sum(axis=1) > 0]
    return out


def monthly_vol(ret: pd.Series) -> np.ndarray:
    """ln of the realized volatility of consecutive blocks of 21 sessions; its standard deviation is the volatility of
    volatility."""
    k = len(ret) // MONTH
    x = ret.to_numpy()[: k * MONTH].reshape(k, MONTH)
    return 0.5 * np.log((x**2).mean(axis=1) * ANNUALIZATION)


def _in_sample(d: pd.DataFrame, sample: Sample, episodes: bool) -> pd.DataFrame:
    keep = (d.index >= pd.Timestamp(sample.start)) & (d.index <= pd.Timestamp(sample.end))
    if not episodes:
        for a, b in sample.episodes:
            keep &= ~((d.index >= pd.Timestamp(a)) & (d.index <= pd.Timestamp(b)))
    return d[keep]


def table(traded: dict[tuple[str, str], pd.DataFrame], sample: Sample, episodes: bool = True) -> pd.DataFrame:
    """Risk of every book, and the change in its volatility of volatility against the 60-day rule."""
    rows = []
    for (book, model), d in traded.items():
        d = _in_sample(d, sample, episodes)
        base = monthly_vol(_in_sample(traded[book, RULE], sample, episodes)["ret"])
        x, r = monthly_vol(d["ret"]), d["ret"]
        vol = r.std() * math.sqrt(ANNUALIZATION)
        month = (1 + r * 0.10 / vol).groupby(r.index.to_period("M")).prod() - 1
        row = {"book": book, "model": model, "days": len(r), "volatility": vol,
               "sharpe": r.mean() * ANNUALIZATION / vol, "vol_of_vol": float(x.std(ddof=1)),
               "worst_month_at_10pct_vol": float(month.min()), "traded_a_year": d["traded"].mean() * ANNUALIZATION}
        if model != RULE:
            draws = bootstrap(lambda a, b: a.std(ddof=1) - b.std(ddof=1), x, base, block=BLOCK_MONTHS)
            lo, hi = interval(draws)
            row |= {"change": float(x.std(ddof=1) - base.std(ddof=1)), "lo90": lo, "hi90": hi}
        rows.append(row)
    return pd.DataFrame(rows)
