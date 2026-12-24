from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ANNUALIZATION, HALFLIFE, HORIZONS, MIN_TRAIN, REFIT_EVERY, Sample
from .estimators import forward_sum
from .stats import diebold_mariano, mean_interval, p_better, windows

VARIANCE_FLOOR = 1e-10
BASE_FEATURES = ["log_rv_d", "log_rv_w", "log_rv_m"]
FULL_FEATURES = [*BASE_FEATURES, "r_neg_d", "r_neg_w", "log_volume_rel"]
IV_FEATURES = [*BASE_FEATURES, "log_iv"]


def har_features(results: pd.DataFrame) -> pd.DataFrame:
    var = results["var_daily"].clip(lower=VARIANCE_FLOOR)
    r_neg = results["r_cc"].clip(upper=0)
    volume = results["volume"]
    return pd.DataFrame(
        {
            "log_rv_d": np.log(var),
            "log_rv_w": np.log(var.rolling(5).mean()),
            "log_rv_m": np.log(var.rolling(22).mean()),
            "r_neg_d": r_neg,
            "r_neg_w": r_neg.rolling(5).mean(),
            "log_volume_rel": np.log(volume / volume.shift(1).rolling(22).mean()),
            "log_iv": np.log((results["vix"] / 100) ** 2 / ANNUALIZATION),
        },
        index=results.index,
    )


def forward_mean_variance(results: pd.DataFrame, horizon: int) -> pd.Series:
    var = results["var_daily"].clip(lower=VARIANCE_FLOOR)
    return forward_sum(var, horizon) / horizon


def fit_har(
    results: pd.DataFrame,
    horizon: int,
    features: list[str],
    start: str | None = None,
    end: str | None = None,
):
    import statsmodels.api as sm

    data = pd.concat(
        [np.log(forward_mean_variance(results, horizon)).rename("y"), har_features(results)[features]],
        axis=1,
    ).dropna()
    if start is not None:
        data = data.loc[data.index >= pd.Timestamp(start)]
    if end is not None:
        data = data.loc[data.index < pd.Timestamp(end)]
    model = sm.OLS(data["y"], sm.add_constant(data[features]))
    return model.fit(cov_type="HAC", cov_kwds={"maxlags": horizon})


def out_of_sample_har(
    results: pd.DataFrame,
    horizon: int,
    features: list[str],
    min_train: int = 250,
    refit_every: int = 5,
    rows: pd.Series | None = None,
) -> pd.Series:
    """Log-HAR forecasts on an expanding window. ``rows`` limits the days it may learn from."""
    x = har_features(results)[features].assign(const=1.0)[["const", *features]].to_numpy()
    y = np.log(forward_mean_variance(results, horizon)).to_numpy()
    usable = ~np.isnan(x).any(axis=1) & ~np.isnan(y)
    if rows is not None:
        usable &= rows.to_numpy()

    forecasts = np.full(len(y), np.nan)
    coef, resid_var, last_fit = None, 0.0, -refit_every
    for i in range(len(y)):
        if np.isnan(x[i]).any():
            continue
        train = usable.copy()
        train[max(i - horizon + 1, 0) :] = False
        if train.sum() < min_train:
            continue
        if coef is None or i - last_fit >= refit_every:
            coef, *_ = np.linalg.lstsq(x[train], y[train], rcond=None)
            resid = y[train] - x[train] @ coef
            resid_var = float(resid.var(ddof=x.shape[1]))
            last_fit = i
        forecasts[i] = np.exp(x[i] @ coef + resid_var / 2)
    return pd.Series(forecasts, index=results.index, name="har_forecast")


def qlike_series(realized: pd.Series, forecast: pd.Series) -> pd.Series:
    data = pd.concat([realized, forecast], axis=1).dropna()
    ratio = data.iloc[:, 0] / data.iloc[:, 1]
    return ratio - np.log(ratio) - 1


def qlike(realized: pd.Series, forecast: pd.Series) -> float:
    return float(qlike_series(realized, forecast).mean())


@dataclass(frozen=True)
class MincerZarnowitz:
    intercept: float
    slope: float
    r2: float
    n: int


def mincer_zarnowitz_log(forecast: pd.Series, realized: pd.Series) -> MincerZarnowitz:
    data = pd.concat([np.log(forecast), np.log(realized)], axis=1).dropna()
    data.columns = ["x", "y"]
    slope, intercept = np.polyfit(data["x"], data["y"], 1)
    r2 = float(data.corr().iloc[0, 1] ** 2)
    return MincerZarnowitz(float(intercept), float(slope), r2, len(data))


def make_forecasts(results: pd.DataFrame, horizon: int, min_train: int, refit_every: int,
                   rows: pd.Series | None = None) -> dict[str, pd.Series]:
    """Forecasts of the mean daily variance over the next ``horizon`` sessions, by day of origin."""
    var = results["var_daily"]
    out = {
        "random walk (22d mean)": var.rolling(22).mean(),
        "EWMA (60d half-life)": var.ewm(halflife=HALFLIFE, min_periods=HALFLIFE).mean(),
    }
    for name, features in (("HAR", BASE_FEATURES), ("HAR + leverage + volume", FULL_FEATURES),
                           ("HAR + implied", IV_FEATURES)):
        out[name] = out_of_sample_har(results, horizon, features, min_train, refit_every, rows)
    return out


def evaluate_forecasts(
    results: pd.DataFrame,
    horizon: int,
    min_train: int,
    refit_every: int,
    start: str | None = None,
    end: str | None = None,
    reference: str = "HAR",
) -> pd.DataFrame:
    realized = forward_mean_variance(results, horizon)
    forecasts = make_forecasts(results, horizon, min_train, refit_every)
    common = pd.concat([realized, *forecasts.values()], axis=1).dropna().index
    if start is not None:
        common = common[common >= pd.Timestamp(start)]
    if end is not None:
        common = common[common < pd.Timestamp(end)]
    if len(common) == 0:
        raise ValueError("No overlapping out-of-sample forecasts in the requested period")
    rows = []
    losses = {name: qlike_series(realized.loc[common], f.loc[common]) for name, f in forecasts.items()}
    for name, forecast in forecasts.items():
        mz = mincer_zarnowitz_log(forecast.loc[common], realized.loc[common])
        t, p = diebold_mariano(losses[name], losses[reference], lags=horizon) if name != reference else (np.nan, np.nan)
        rows.append(
            {
                "model": name,
                "qlike": float(losses[name].mean()),
                f"dm_t_vs_{reference}": t,
                "dm_p": p,
                "mz_slope": mz.slope,
                "mz_r2": mz.r2,
                "n": mz.n,
            }
        )
    return pd.DataFrame(rows).set_index("model")


def study(results: dict[str, pd.DataFrame], horizons=HORIZONS) -> dict[tuple[str, int], pd.DataFrame]:
    """H2: forecasts for every market and horizon, next to what followed (column ``realized``).

    All models learn from the same days, those with an index: otherwise HAR alone would have a longer history."""
    out = {}
    for ticker, res in results.items():
        rows = har_features(res)[[*FULL_FEATURES, "log_iv"]].notna().all(axis=1)
        for h in horizons:
            forecasts = make_forecasts(res, h, MIN_TRAIN, REFIT_EVERY, rows)
            out[ticker, h] = pd.DataFrame({"realized": forward_mean_variance(res, h), **forecasts}).where(rows)
    return out


def utility(realized: pd.Series, forecast: pd.Series) -> pd.Series:
    """Yearly utility, in basis points, of an investor who holds risk constant with this forecast.

    Bollerslev, Hood, Huss and Pedersen (2018): a Sharpe ratio of 0.4 and a risk aversion of 2; 400 with perfect
    foresight."""
    ratio = realized / forecast
    return 1e4 * (0.08 * np.sqrt(ratio) - 0.04 * ratio)


def table(forecasts: dict[tuple[str, int], pd.DataFrame], sample: Sample, episodes: bool = True) -> pd.DataFrame:
    """Loss of every forecast in a sample, its test against HAR and its value against HAR and the 60-day EWMA."""
    rows = []
    for (ticker, h), f in forecasts.items():
        f = f[windows(f.index, h, sample, episodes)].dropna()
        loss = {m: qlike_series(f["realized"], f[m]) for m in f.columns[1:]}
        value = {m: utility(f["realized"], f[m]) for m in loss}
        for m in loss:
            row = {"market": ticker, "horizon": h, "model": m, "days": len(f), "qlike": float(loss[m].mean())}
            if m != "HAR":
                t = diebold_mariano(loss[m], loss["HAR"], lags=h)[0]
                row |= {"against_har": loss[m].mean() / loss["HAR"].mean() - 1, "t": t, "p_one_sided": p_better(t)}
            for other, name in (("HAR", "har"), ("EWMA (60d half-life)", "ewma")):
                if m == "HAR + implied" or (m == "HAR" and name == "ewma"):
                    d = value[m] - value[other]
                    lo, hi = mean_interval(d)
                    row |= {f"bp_over_{name}": float(d.mean()), f"bp_over_{name}_lo90": lo, f"bp_over_{name}_hi90": hi}
            rows.append(row)
    return pd.DataFrame(rows)
