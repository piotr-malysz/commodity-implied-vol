import numpy as np
import pandas as pd
import pytest

from impvol.estimators import build_results, daily_variance, forward_realized_vol


def test_daily_variance_is_unbiased_and_steadier_than_squared_returns(gbm_frame):
    variance = daily_variance(gbm_frame).iloc[1:]
    squared = np.log(gbm_frame["Close"]).diff().iloc[1:] ** 2
    assert variance.mean() == pytest.approx(0.01**2, rel=0.08)
    assert squared.mean() == pytest.approx(0.01**2, rel=0.1)
    assert variance.std() < 0.5 * squared.std()


def test_forward_realized_vol_uses_next_sessions_only():
    r = pd.Series([0.01, -0.02, 0.03, 0.0, 0.04, -0.01])
    out = forward_realized_vol(r, horizon=2)
    expected_first = np.sqrt(252 / 2 * (0.02**2 + 0.03**2)) * 100
    assert out.iloc[0] == pytest.approx(expected_first)
    assert out.iloc[-2:].isna().all()
    assert out.iloc[:-2].notna().all()


def test_every_session_but_the_first_has_a_variance(gbm_frame):
    res = build_results(gbm_frame)
    assert res["var_daily"].isna().tolist() == [True] + [False] * (len(res) - 1)
    assert (res["var_daily"].iloc[1:] >= 0).all()


def test_inconsistent_bars_are_rejected():
    frame = pd.DataFrame(
        {"Open": [100.0, 100.0], "High": [101.0, 101.0], "Low": [99.0, 99.0], "Close": [100.0, 103.0]},
        index=pd.bdate_range("2020-01-01", periods=2),
    )
    with pytest.raises(ValueError, match="Garman-Klass"):
        daily_variance(frame)
