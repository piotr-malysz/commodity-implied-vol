from dataclasses import dataclass
from typing import Literal

SpreadMethod = Literal["none", "tick", "corwin_schultz"]

ANNUALIZATION = 252


@dataclass(frozen=True)
class Config:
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
