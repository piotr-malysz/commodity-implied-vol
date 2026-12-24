"""H1: how far implied volatility sits above the volatility that follows. Exploratory: does the gap predict prices?"""
import numpy as np
import pandas as pd

from .config import ANNUALIZATION, MONTH, Sample
from .stats import mean_interval, windows


def log_ratio(res: pd.DataFrame) -> pd.Series:
    """ln of realized over implied variance by day; realized over the next 21 sessions, from closes."""
    return 2.0 * np.log(res["rv_fwd"] / res["vix"])


def table(results: dict[str, pd.DataFrame], sample: Sample, episodes: bool = True) -> pd.DataFrame:
    rows = []
    for ticker, res in results.items():
        keep = windows(res.index, MONTH, sample, episodes)
        x = log_ratio(res)[keep].dropna()
        gap = (res["vix"] - res["rv_fwd"])[x.index]
        lo, hi = mean_interval(x)
        rows.append({"market": ticker, "days": len(x), "implied_above_share": float((x < 0).mean()),
                     "implied_over_realized": float(np.exp(-x.mean() / 2) - 1), "median_gap_pp": float(gap.median()),
                     "log_ratio": float(x.mean()), "lo90": lo, "hi90": hi})
    return pd.DataFrame(rows)


def returns(results: dict[str, pd.DataFrame], forecasts: dict, sample: Sample, episodes: bool = True) -> pd.DataFrame:
    """Exploratory: does ln(index variance / HAR forecast) predict the fund's return over the next 21 sessions?

    Slope for one standard deviation of the gap, in % of price, with a Newey-West t (42 lags)."""
    rows = []
    for ticker, res in results.items():
        gap = np.log((res["vix"] / 100) ** 2 / ANNUALIZATION / forecasts[ticker, MONTH]["HAR"])
        ahead = 100 * res["r_cc"].rolling(MONTH).sum().shift(-MONTH)
        d = pd.DataFrame({"x": gap, "y": ahead})[windows(res.index, MONTH, sample, episodes)].dropna()
        x, y = ((d["x"] - d["x"].mean()) / d["x"].std()).to_numpy(), (d["y"] - d["y"].mean()).to_numpy()
        slope = x @ y / (x @ x)
        u = x * (y - slope * x)
        var = u @ u + sum(2 * (1 - k / 43) * (u[k:] @ u[:-k]) for k in range(1, 43))
        rows.append({"market": ticker, "days": len(d), "slope_pct": slope, "t": slope * (x @ x) / np.sqrt(var),
                     "r2": float(np.corrcoef(x, y)[0, 1] ** 2)})
    return pd.DataFrame(rows)
