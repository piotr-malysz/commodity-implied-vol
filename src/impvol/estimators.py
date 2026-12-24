import numpy as np
import pandas as pd

from .config import ANNUALIZATION, Config
from .spread import apply_spread_correction, estimate_spread

LN2 = np.log(2.0)


def daily_variance_components(raw: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    prev_close = raw["Close"].shift(1)
    r_on = np.log(raw["Open"] / prev_close)
    r_oc = np.log(clean["Close"] / clean["Open"])
    up = np.log(clean["High"] / clean["Open"])
    down = np.log(clean["Low"] / clean["Open"])
    log_range = np.log(clean["High"] / clean["Low"])

    out = pd.DataFrame(index=raw.index)
    out["r_cc"] = np.log(raw["Close"] / prev_close)
    out["r_on"] = r_on
    out["r_oc"] = r_oc
    out["var_parkinson"] = log_range**2 / (4 * LN2)
    out["var_gk"] = 0.5 * log_range**2 - (2 * LN2 - 1) * r_oc**2
    out["var_rs"] = up * (up - r_oc) + down * (down - r_oc)
    out["var_daily"] = r_on**2 + out["var_gk"]

    if (out["var_gk"].dropna() < -1e-14).any():
        raise ValueError("Negative Garman-Klass variance: OHLC is inconsistent after spread correction")
    return out


def yang_zhang_variance(components: pd.DataFrame, window: int = 21) -> pd.Series:
    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    var_on = components["r_on"].rolling(window).var()
    var_oc = components["r_oc"].rolling(window).var()
    var_rs = components["var_rs"].rolling(window).mean()
    return var_on + k * var_oc + (1 - k) * var_rs


def annualized_vol_pct(variance_per_day: pd.Series | float) -> pd.Series | float:
    return np.sqrt(ANNUALIZATION * variance_per_day) * 100


def forward_sum(series: pd.Series, horizon: int) -> pd.Series:
    indexer = pd.api.indexers.FixedForwardWindowIndexer(window_size=horizon)
    return series.shift(-1).rolling(indexer, min_periods=horizon).sum()


def forward_realized_vol(r_cc: pd.Series, horizon: int = 21) -> pd.Series:
    return np.sqrt(ANNUALIZATION / horizon * forward_sum(r_cc**2, horizon)) * 100


def build_results(frame: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    spread = estimate_spread(frame, cfg.spread_method, cfg.tick_size, cfg.cs_window)
    components = daily_variance_components(frame, apply_spread_correction(frame, spread))
    w = cfg.window

    res = components.copy()
    res["spread"] = spread
    res["volume"] = frame["Volume"]
    res["vix"] = frame.get("VIX", np.nan)
    res["rv_gk_roll"] = annualized_vol_pct(components["var_daily"].rolling(w).mean())
    res["rv_yz_roll"] = annualized_vol_pct(yang_zhang_variance(components, w))
    res["rv_cc_roll"] = annualized_vol_pct((components["r_cc"] ** 2).rolling(w).mean())
    res["rv_fwd"] = forward_realized_vol(components["r_cc"], w)
    res["vrp_vol"] = res["vix"] - res["rv_fwd"]
    res["vrp_var"] = (res["vix"] / 100) ** 2 - (res["rv_fwd"] / 100) ** 2
    return res
