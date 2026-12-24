from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ANNUALIZATION
from .estimators import forward_sum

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
) -> pd.Series:
    x = har_features(results)[features].assign(const=1.0)[["const", *features]].to_numpy()
    y = np.log(forward_mean_variance(results, horizon)).to_numpy()
    usable = ~np.isnan(x).any(axis=1) & ~np.isnan(y)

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


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, lags: int) -> tuple[float, float]:
    """Diebold-Mariano t-statistic of mean(loss_a - loss_b) with a Newey-West variance.

    Positive t: model a has the larger loss. Use lags >= horizon - 1, because forecasts of overlapping
    multi-day targets have autocorrelated errors."""
    d = (loss_a - loss_b).dropna().to_numpy(float)
    n = len(d)
    u = d - d.mean()
    var = u @ u / n
    for k in range(1, lags + 1):
        var += 2.0 * (1.0 - k / (lags + 1.0)) * (u[k:] @ u[:-k]) / n
    t = float(d.mean() / np.sqrt(var / n))
    from scipy import stats

    return t, float(2.0 * stats.norm.sf(abs(t)))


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
    forecasts = {
        "random walk (22d mean)": results["var_daily"].rolling(22).mean(),
        "EWMA (60d half-life)": results["var_daily"].ewm(halflife=60, min_periods=60).mean(),
        "HAR": out_of_sample_har(results, horizon, BASE_FEATURES, min_train, refit_every),
        "HAR + leverage + volume": out_of_sample_har(results, horizon, FULL_FEATURES, min_train, refit_every),
        "HAR + implied": out_of_sample_har(results, horizon, IV_FEATURES, min_train, refit_every),
    }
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
