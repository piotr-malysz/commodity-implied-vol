"""H3: does implied volatility set better one-day limits than the market model of egarch-x-skewt?

The limit of a position is the expected shortfall of its worst 2.5% of days. Four ways to set it, all with data up to
the previous close and parameters set each January:

- 60-day rule: an EWMA volatility times the normal multiple;
- market model: the GARCH of garch.py with Hansen's skewed t;
- implied: the index at the previous close, as a daily volatility, times the multiple that the market's own past worst
  days had in units of the index;
- market model + implied: both variances combined with weights from the past, then the same kind of multiple.

Limits are compared by the joint loss of VaR and expected shortfall. For a limit that keeps its promise the mean loss is
the mean of ln(expected shortfall), so a change d is worth as much as a limit changed by exp(d) - 1 at the same safety:
3% tighter for d = -0.03, 22% for d = -0.25. Only differences count: the level of the loss depends on the unit of the
returns.
"""
import math

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

from . import garch
from .config import ALPHA, ANNUALIZATION, HALFLIFE, MIN_TRAIN, TAIL_HISTORY, Sample
from .stats import diebold_mariano, fz0, kupiec, p_better, windows

SIDES = {"long": 1, "short": -1}
RULE, MODEL, IMPLIED, BOTH = "60-day rule", "market model", "implied", "market model + implied"
NORMAL_VAR = -float(stats.norm.ppf(ALPHA))
NORMAL_ES = float(stats.norm.pdf(NORMAL_VAR) / ALPHA)
LAGS = 10  # Newey-West


def past_tail(z: pd.Series, years) -> pd.DataFrame:
    """VaR and expected shortfall of z by its own past values, set each January from the last TAIL_HISTORY of them."""
    out = pd.DataFrame(np.nan, z.index, ["v", "e"])
    for year in years:
        past = np.sort(z[z.index < f"{year}-01-01"].dropna().to_numpy()[-TAIL_HISTORY:])
        k = max(int(len(past) * ALPHA), 1)
        out.loc[z.index.year == year, ["v", "e"]] = -past[k - 1], -past[:k].mean()
    return out


def _combined(r: pd.Series, model: pd.Series, index: pd.Series, years) -> pd.Series:
    """ln s2 = a + b ln s2_model + c ln s2_index, estimated each January on the past by Gaussian quasi-likelihood.

    The first estimate also fills the days before the first year, which only the past tail uses."""
    lm, li = np.log(model), np.log(index)
    known = (lm.notna() & li.notna() & r.notna()).to_numpy()
    out = pd.Series(np.nan, r.index)
    for year in years:
        past = known & (r.index < f"{year}-01-01")
        x, r2 = np.column_stack([np.ones(past.sum()), lm[past], li[past]]), r[past].to_numpy() ** 2
        b = minimize(lambda q, x=x, r2=r2: float(np.mean(x @ q + r2 * np.exp(-(x @ q)))), [0.0, 0.5, 0.5],
                     method="BFGS").x
        now = (r.index < f"{year + 1}-01-01") if year == years[0] else (r.index.year == year)
        out[now] = np.exp(b[0] + b[1] * lm + b[2] * li)[now]
    return out


def first_year(res: pd.DataFrame) -> int:
    """The first year with MIN_TRAIN closes of the volatility index before it."""
    return next(y for y in range(res.index[0].year, res.index[-1].year + 1)
                if res["vix"][res.index < f"{y}-01-01"].notna().sum() >= MIN_TRAIN)


def market_model(res: pd.DataFrame, petroleum: bool) -> pd.DataFrame:
    """Walk-forward forecasts of garch.py. They start two years before the first limit, for _combined to learn from."""
    return garch.walk_forward(100.0 * res["r_cc"].dropna(), petroleum, first_year(res) - 2)


def forecasts(res: pd.DataFrame, model: pd.DataFrame, extra_lag: int = 0) -> dict[tuple[str, str], pd.DataFrame]:
    """VaR and expected shortfall (positive, % of the position) by model and side, for the day in the index.

    ``model`` comes from market_model; ``extra_lag=1`` takes the volatility index one more day old."""
    r = 100.0 * res["r_cc"]
    years = list(range(first_year(res), r.index[-1].year + 1))
    index = res["vix"].shift(1 + extra_lag) ** 2 / ANNUALIZATION
    ewma = np.sqrt((r**2).ewm(halflife=HALFLIFE, min_periods=HALFLIFE).mean()).shift(1)
    both = _combined(r, model["s2"].reindex(r.index), index, years)
    out = {}
    for name, side in SIDES.items():
        out[RULE, name] = pd.DataFrame({"v": NORMAL_VAR * ewma, "e": NORMAL_ES * ewma})
        out[MODEL, name] = garch.tails(model, side).reindex(r.index)
        for label, s2 in ((IMPLIED, index), (BOTH, both)):
            s = np.sqrt(s2)
            out[label, name] = past_tail(side * r / s, years).mul(s, axis=0)
    return out


def losses(res: pd.DataFrame, limits: dict, sample: Sample, episodes: bool = True) -> dict[str, pd.DataFrame]:
    """By side, a table by day: the P&L, and per model the loss, the breach and the promised expected shortfall."""
    r = 100.0 * res["r_cc"]
    day = pd.Series(windows(r.index, 1, sample, episodes), r.index).shift(1, fill_value=False)
    out = {}
    for name, side in SIDES.items():
        x = side * r
        table = {"pnl": x}
        for (model, s), f in limits.items():
            if s == name:
                table |= {(model, "loss"): pd.Series(fz0(x, -f["v"], -f["e"], ALPHA), r.index).where(f["v"].notna()),
                          (model, "breach"): (x < -f["v"]).astype(float), (model, "es"): f["e"]}
        out[name] = pd.DataFrame(table)[day].dropna()
    return out


def table(results: dict[str, pd.DataFrame], limits: dict[str, dict], sample: Sample,
          episodes: bool = True) -> pd.DataFrame:
    """Coverage and loss of every limit, and Diebold-Mariano tests of the implied limit against its rivals."""
    rows = []
    for ticker, f in limits.items():
        for side, d in losses(results[ticker], f, sample, episodes).items():
            for model in (RULE, MODEL, IMPLIED, BOTH):
                hit = d[model, "breach"].to_numpy() > 0
                rate, p = kupiec(hit, ALPHA)
                over = -d["pnl"][hit].mean() / d[model, "es"][hit].mean() if hit.any() else math.nan
                row = {"market": ticker, "side": side, "model": model, "days": len(d), "breaches": rate, "kupiec_p": p,
                       "loss_over_promised": over, "fz_loss": d[model, "loss"].mean()}
                for rival, label in ((MODEL, "model"), (RULE, "rule")):
                    if model not in (rival, RULE):
                        ours, theirs = d[model, "loss"], d[rival, "loss"]
                        t = diebold_mariano(ours, theirs, LAGS)[0]
                        row |= {f"loss_minus_{label}": ours.mean() - theirs.mean(), f"t_{label}": t,
                                f"p_{label}": p_better(t)}
                rows.append(row)
    return pd.DataFrame(rows)
