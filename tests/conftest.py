import numpy as np
import pandas as pd
import pytest


def simulate_ohlc(
    n_days: int = 1500,
    sigma_day: float = 0.01,
    overnight_share: float = 0.2,
    steps: int = 1000,
    spread: float = 0.0,
    seed: int = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sigma_on = sigma_day * np.sqrt(overnight_share)
    sigma_step = sigma_day * np.sqrt(1 - overnight_share) / np.sqrt(steps)

    gaps = sigma_on * rng.standard_normal(n_days)
    paths = np.cumsum(sigma_step * rng.standard_normal((n_days, steps)), axis=1)
    day_close = paths[:, -1]
    log_open = np.cumsum(gaps + np.concatenate([[0.0], day_close[:-1]]))
    log_open += np.log(100.0)

    open_ = np.exp(log_open)
    high = open_ * np.exp(np.maximum(paths.max(axis=1), 0.0))
    low = open_ * np.exp(np.minimum(paths.min(axis=1), 0.0))
    close = open_ * np.exp(day_close)

    if spread > 0:
        half = spread / 2
        high = high * (1 + half)
        low = low * (1 - half)
        open_ = open_ * (1 + half * rng.choice([-1.0, 1.0], n_days))
        close = close * (1 + half * rng.choice([-1.0, 1.0], n_days))

    index = pd.bdate_range("2010-01-01", periods=n_days)
    volume = np.exp(rng.normal(15, 0.3, n_days))
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume, "VIX": 20.0},
        index=index,
    )


@pytest.fixture(scope="session")
def gbm_frame() -> pd.DataFrame:
    return simulate_ohlc()
