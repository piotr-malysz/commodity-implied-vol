"""H5: is a put worth its price against simply holding a smaller position?

Every session a holder of the fund looks 21 sessions ahead and can either buy a put struck at 90% of the price or hold
a smaller position with the same expected shortfall. The drift of the sample is taken out, so that a rising market does
not count as a cost of protection. Without a drift the smaller position costs nothing, so the put is the better choice
only if it pays out more than its price.

The put is priced with Black-76 at the index itself, one volatility for every strike and no trading cost. Real puts this
far below the price cost more, so the test leans towards the put. Two checks: a price at a 10% higher volatility, and a
put struck one standard deviation of the 21 sessions below the price, which is near 90% for oil and 95% for gold.
"""
import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import ANNUALIZATION, MARKUP, MONTH, SHORTFALL_TAIL, STRIKE, Sample
from .stats import mean_interval, windows

PUTS = {"90%": (STRIKE, 0.0), "90%, dearer by 10% in volatility": (STRIKE, MARKUP), "one deviation below": (None, 0.0)}
MAIN_PUT = "90%"


def put_price(strike, sigma, years: float):
    """Black-76 put on a forward of 1, no discounting."""
    sd = np.asarray(sigma, float) * math.sqrt(years)
    d1 = -np.log(strike) / sd + 0.5 * sd
    return strike * norm.cdf(sd - d1) - norm.cdf(-d1)


def shortfall(x) -> float:
    """Average loss of the worst outcomes, positive."""
    x = np.asarray(x, float)
    k = max(int(len(x) * SHORTFALL_TAIL), 1)
    return -float(np.partition(x, k - 1)[:k].mean())


def outcomes(res: pd.DataFrame, sample: Sample, episodes: bool = True, put: str = MAIN_PUT) -> pd.DataFrame:
    """By day of purchase, as a share of the price: the fund's return over the next 21 sessions without drift, the
    price of the put and what it pays."""
    strike, markup = PUTS[put]
    keep = windows(res.index, MONTH, sample, episodes) & res["vix"].notna().to_numpy()
    ahead = res["r_cc"].rolling(MONTH).sum().shift(-MONTH)[keep]
    x = np.expm1(ahead - ahead.mean())
    x = x - x.mean()
    sigma, years = res["vix"][keep] / 100, MONTH / ANNUALIZATION
    if strike is None:
        strike = np.exp(-sigma * math.sqrt(years))
    price = put_price(strike, (1 + markup) * sigma, years)
    return pd.DataFrame({"fund": x, "price": price, "payoff": np.maximum(strike - 1 - x, 0.0)})


def table(results: dict[str, pd.DataFrame], sample: Sample, episodes: bool = True) -> pd.DataFrame:
    rows = []
    for ticker, res in results.items():
        for put in PUTS:
            o = outcomes(res, sample, episodes, put)
            net = 100 * (o["payoff"] - o["price"])
            protected = shortfall(o["fund"] + o["payoff"] - o["price"])
            lo, hi = mean_interval(net)
            rows.append({"market": ticker, "put": put, "days": len(o),
                         "price_pct": 100 * o["price"].mean(), "payoff_pct": 100 * o["payoff"].mean(),
                         "pays_out_share": (o["payoff"] > 0).mean(), "net_pp": net.mean(), "lo90": lo, "hi90": hi,
                         "shortfall_fund_pct": 100 * shortfall(o["fund"]), "shortfall_put_pct": 100 * protected,
                         "equal_position": protected / shortfall(o["fund"])})
    return pd.DataFrame(rows)


def by_price(results: dict[str, pd.DataFrame], forecasts: dict, sample: Sample, cuts: dict | None = None,
             episodes: bool = True) -> tuple[pd.DataFrame, dict]:
    """The put's net gain when the index is low, middling or high against the HAR forecast for the same 21 sessions.

    The cuts are the terciles of the research sample; pass them in for the holdout."""
    rows, used = [], {}
    for ticker, res in results.items():
        o = outcomes(res, sample, episodes)
        index = (res["vix"] / 100) ** 2 / ANNUALIZATION
        dear = np.log(index / forecasts[ticker, MONTH]["HAR"]).reindex(o.index).dropna()
        lo, hi = cuts[ticker] if cuts else dear.quantile([1 / 3, 2 / 3])
        used[ticker] = [float(lo), float(hi)]
        net = 100 * (o["payoff"] - o["price"])[dear.index]
        for name, m in (("low", dear <= lo), ("middle", (dear > lo) & (dear <= hi)), ("high", dear > hi)):
            rows.append({"market": ticker, "index_against_forecast": name, "days": int(m.sum()),
                         "price_pct": 100 * o["price"][m[m].index].mean(),
                         "payoff_pct": 100 * o["payoff"][m[m].index].mean(), "net_pp": float(net[m].mean())})
    return pd.DataFrame(rows), used
