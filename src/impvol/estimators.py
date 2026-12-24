"""Daily variance of a fund from its bars, and the volatility of the sessions that follow."""
import numpy as np
import pandas as pd

from .config import ANNUALIZATION, MONTH

LN2 = np.log(2.0)


def daily_variance(bars: pd.DataFrame) -> pd.Series:
    """Garman-Klass for the session plus the squared overnight return."""
    overnight = np.log(bars["Open"] / bars["Close"].shift(1))
    move = np.log(bars["Close"] / bars["Open"])
    session = 0.5 * np.log(bars["High"] / bars["Low"]) ** 2 - (2 * LN2 - 1) * move**2
    if (session.dropna() < -1e-14).any():
        raise ValueError("Negative Garman-Klass variance: the bars are inconsistent")
    return overnight**2 + session


def forward_sum(series: pd.Series, horizon: int) -> pd.Series:
    indexer = pd.api.indexers.FixedForwardWindowIndexer(window_size=horizon)
    return series.shift(-1).rolling(indexer, min_periods=horizon).sum()


def forward_realized_vol(r_cc: pd.Series, horizon: int = MONTH) -> pd.Series:
    """Volatility of the next ``horizon`` sessions from closes, in % a year."""
    return np.sqrt(ANNUALIZATION / horizon * forward_sum(r_cc**2, horizon)) * 100


def build_results(bars: pd.DataFrame) -> pd.DataFrame:
    """What every test works with: the return from close to close, the variance of the day, the volume, the volatility
    index (column vix, whichever index it is) and the volatility that followed."""
    r_cc = np.log(bars["Close"] / bars["Close"].shift(1))
    return pd.DataFrame({"r_cc": r_cc, "var_daily": daily_variance(bars), "volume": bars["Volume"], "vix": bars["VIX"],
                         "rv_fwd": forward_realized_vol(r_cc)})
