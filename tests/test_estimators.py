import numpy as np
import pandas as pd
import pytest

from realized_vol.config import Config
from realized_vol.estimators import (
    build_results,
    daily_variance_components,
    forward_realized_vol,
    yang_zhang_variance,
)


def test_estimators_are_unbiased_on_simulated_gbm(gbm_frame):
    sigma_day, overnight_share = 0.01, 0.2
    total = sigma_day**2
    intraday = total * (1 - overnight_share)
    comp = daily_variance_components(gbm_frame, gbm_frame).iloc[1:]

    assert comp["var_parkinson"].mean() == pytest.approx(intraday, rel=0.08)
    assert comp["var_gk"].mean() == pytest.approx(intraday, rel=0.08)
    assert comp["var_rs"].mean() == pytest.approx(intraday, rel=0.08)
    assert comp["var_daily"].mean() == pytest.approx(total, rel=0.08)
    assert (comp["r_cc"] ** 2).mean() == pytest.approx(total, rel=0.1)
    assert yang_zhang_variance(comp, 21).mean() == pytest.approx(total, rel=0.08)


def test_range_estimators_are_more_efficient_than_close_to_close(gbm_frame):
    comp = daily_variance_components(gbm_frame, gbm_frame).iloc[1:]
    intraday = comp["var_gk"]
    squared_oc = comp["r_oc"] ** 2
    assert intraday.std() / intraday.mean() < 0.6 * squared_oc.std() / squared_oc.mean()


def test_forward_realized_vol_uses_next_sessions_only():
    r = pd.Series([0.01, -0.02, 0.03, 0.0, 0.04, -0.01])
    out = forward_realized_vol(r, horizon=2)
    expected_first = np.sqrt(252 / 2 * (0.02**2 + 0.03**2)) * 100
    assert out.iloc[0] == pytest.approx(expected_first)
    assert out.iloc[-2:].isna().all()
    assert out.iloc[:-2].notna().all()


def test_build_results_has_no_negative_or_missing_variance(gbm_frame):
    for method in ["none", "tick", "corwin_schultz"]:
        res = build_results(gbm_frame, Config(spread_method=method)).iloc[30:]
        assert (res["var_gk"] >= 0).all()
        assert res["var_daily"].notna().all()
        assert res["rv_yz_roll"].notna().all()


def test_build_results_rejects_inconsistent_ohlc():
    frame = pd.DataFrame(
        {"Open": [100.0, 100.0], "High": [101.0, 101.0], "Low": [99.0, 99.0], "Close": [100.0, 103.0]},
        index=pd.bdate_range("2020-01-01", periods=2),
    )
    with pytest.raises(ValueError, match="Garman-Klass"):
        daily_variance_components(frame, frame)
