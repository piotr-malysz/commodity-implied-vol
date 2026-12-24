"""Fixed choices of the study, and the options of the one-ticker report.

Everything a result depends on is set here, so that a change shows in one diff.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

DATA = Path("data")  # downloads, not in git
RESULTS = Path("results")
FIGURES = Path("figures")

ANNUALIZATION = 252
MONTH = 21  # sessions; OVX and GVZ look 30 calendar days ahead


@dataclass(frozen=True)
class Market:
    name: str
    index: str  # implied volatility index, a FRED series
    petroleum: bool = False  # moved by the EIA's weekly petroleum report


# The funds behind the options of the two indexes, then other funds that the same indexes might describe.
MAIN = {"USO": Market("Oil", "OVXCLS", petroleum=True), "GLD": Market("Gold", "GVZCLS")}
OTHERS = {
    "BNO": Market("Brent", "OVXCLS", petroleum=True),
    "UGA": Market("Gasoline", "OVXCLS", petroleum=True),
    "UNG": Market("Natural gas", "OVXCLS"),
    "SLV": Market("Silver", "GVZCLS"),
}
CONTROL = "UNG"  # oil volatility should say little about natural gas
REFERENCE = {"SPY": Market("S&P 500", "VIXCLS")}
MARKETS = MAIN | OTHERS | REFERENCE

DATA_START, DATA_END = "2004-01-01", "2026-11-30"


@dataclass(frozen=True)
class Sample:
    start: str
    end: str
    episodes: tuple[tuple[str, str], ...] = ()  # extreme periods that a second version of each result leaves out


SAMPLES = {
    "research": Sample(DATA_START, "2018-12-31"),
    # The pandemic, and the oil supply shock that began with the hostilities in the Middle East on 28 February 2026.
    "holdout": Sample("2019-01-01", DATA_END, (("2020-03-01", "2020-06-30"), ("2026-02-28", DATA_END))),
}
SCORE_ONCE = {"holdout"}
HOLDOUT_SESSIONS = 1989  # New York trading days, for the power of the tests

HORIZONS = (5, MONTH)  # sessions ahead for the variance forecasts
MIN_TRAIN = 500  # sessions of the index before the first forecast, limit or position
REFIT_EVERY = MONTH
HALFLIFE = 60  # sessions, EWMA volatility of the usual desk rule

ALPHA = 0.025  # tail of the limits, as in the Basel market risk rules
TAIL_HISTORY = 2000  # sessions behind a limit's own past tail

BOOK = ("USO", "BNO", "UGA", "GLD")  # funds whose variance the index helps to forecast in the research sample
TARGET, COST, LOOKBACK = 0.40, 5e-4, 252  # yearly volatility per position, cost per unit traded, sessions of the trend

STRIKE = 0.90  # of the put, as a share of the price
MARKUP = 0.10  # check: a put priced at a volatility 10% above the index
SHORTFALL_TAIL = 0.05  # worst 21-session outcomes when sizing the position with the same expected shortfall

LEVEL = 0.05  # one-sided tests, after Holm within each hypothesis
BLOCK = 63  # sessions per block of the bootstrap
DRAWS = 5000
SEED = 20261224

SpreadMethod = Literal["none", "tick", "corwin_schultz"]


@dataclass(frozen=True)
class Config:
    """Options of `impvol report`."""

    ticker: str = "SPY"
    vix_ticker: str = "^VIX"
    start: str = "2005-01-01"
    end: str = "2025-01-01"
    window: int = 21
    har_horizon: int = 5
    spread_method: SpreadMethod = "none"
    tick_size: float = 0.01
    cs_window: int = 21
    warmup_days: int = 90
    forward_days: int = 45
    oos_min_train: int = 250
    oos_refit_every: int = 5
