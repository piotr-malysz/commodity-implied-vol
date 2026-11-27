import numpy as np
import pandas as pd

from .config import SpreadMethod


def corwin_schultz_spread(frame: pd.DataFrame, window: int = 21) -> pd.Series:
    high, low = frame["High"], frame["Low"]
    prev_close = frame["Close"].shift(1)
    gap_shift = (prev_close - high).clip(lower=0) - (low - prev_close).clip(lower=0)
    high_t, low_t = high + gap_shift, low + gap_shift
    high_p, low_p = high.shift(1), low.shift(1)

    beta = np.log(high_p / low_p) ** 2 + np.log(high_t / low_t) ** 2
    gamma = np.log(np.maximum(high_p, high_t) / np.minimum(low_p, low_t)) ** 2
    k = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    two_day = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    return two_day.rolling(window, min_periods=window // 2).mean().clip(lower=0)


def estimate_spread(
    frame: pd.DataFrame,
    method: SpreadMethod = "none",
    tick_size: float = 0.01,
    cs_window: int = 21,
) -> pd.Series:
    if method == "none":
        return pd.Series(0.0, index=frame.index)
    if method == "tick":
        price = frame["Close_Unadjusted"] if "Close_Unadjusted" in frame else frame["Close"]
        return tick_size / price
    if method == "corwin_schultz":
        return corwin_schultz_spread(frame, cs_window)
    raise ValueError(f"Unknown spread method: {method}")


def apply_spread_correction(frame: pd.DataFrame, spread: pd.Series) -> pd.DataFrame:
    half = spread.reindex(frame.index).fillna(0.0) / 2
    mid = np.sqrt(frame["High"] * frame["Low"])
    out = frame.copy()
    out["High"] = np.maximum(frame["High"] * np.exp(-half), mid)
    out["Low"] = np.minimum(frame["Low"] * np.exp(half), mid)
    out["Open"] = frame["Open"].clip(out["Low"], out["High"])
    out["Close"] = frame["Close"].clip(out["Low"], out["High"])
    return out
