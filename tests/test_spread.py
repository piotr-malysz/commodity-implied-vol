import numpy as np
import pandas as pd
import pytest
from conftest import simulate_ohlc

from realized_vol.estimators import daily_variance_components
from realized_vol.spread import apply_spread_correction, corwin_schultz_spread, estimate_spread


def test_corwin_schultz_recovers_a_wide_spread():
    frame = simulate_ohlc(n_days=1500, sigma_day=0.004, spread=0.01, seed=3)
    estimate = corwin_schultz_spread(frame, window=21).dropna()
    assert estimate.mean() == pytest.approx(0.01, rel=0.15)


def test_corwin_schultz_is_small_without_a_spread(gbm_frame):
    estimate = corwin_schultz_spread(gbm_frame, window=21).dropna()
    assert estimate.mean() < 0.1 * gbm_frame["High"].div(gbm_frame["Low"]).apply(np.log).mean()


def test_zero_spread_correction_is_identity(gbm_frame):
    corrected = apply_spread_correction(gbm_frame, pd.Series(0.0, index=gbm_frame.index))
    pd.testing.assert_frame_equal(corrected, gbm_frame)


def test_spread_correction_keeps_ohlc_consistent(gbm_frame):
    rng = np.random.default_rng(0)
    log_range = np.log(gbm_frame["High"] / gbm_frame["Low"])
    spread = pd.Series(rng.uniform(0, 2, len(gbm_frame)), index=gbm_frame.index) * log_range
    clean = apply_spread_correction(gbm_frame, spread)

    assert (clean["High"] >= clean["Low"]).all()
    assert (clean["Open"].between(clean["Low"], clean["High"])).all()
    assert (clean["Close"].between(clean["Low"], clean["High"])).all()
    comp = daily_variance_components(gbm_frame, clean)
    assert (comp["var_gk"].dropna() >= -1e-14).all()


def test_tick_spread_uses_unadjusted_close():
    frame = pd.DataFrame(
        {"Close": [50.0, 80.0], "Close_Unadjusted": [100.0, 200.0]},
        index=pd.bdate_range("2020-01-01", periods=2),
    )
    spread = estimate_spread(frame, "tick", tick_size=0.01)
    assert spread.tolist() == pytest.approx([1e-4, 5e-5])


def test_unknown_spread_method_raises(gbm_frame):
    with pytest.raises(ValueError):
        estimate_spread(gbm_frame, "bogus")
