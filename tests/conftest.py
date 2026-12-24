import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def gbm_frame() -> pd.DataFrame:
    """Bars of a random walk with a volatility of 1% a day, a fifth of the variance overnight."""
    n_days, steps, sigma_day, overnight_share = 1500, 1000, 0.01, 0.2
    rng = np.random.default_rng(7)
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

    index = pd.bdate_range("2010-01-01", periods=n_days)
    volume = np.exp(rng.normal(15, 0.3, n_days))
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume, "VIX": 20.0},
        index=index,
    )
