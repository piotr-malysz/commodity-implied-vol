import numpy as np
import pandas as pd
import pytest

from impvol import garch


def simulate(n=2500, seed=5):
    """Daily returns in % whose variance follows an EGARCH, on business days."""
    rng = np.random.default_rng(seed)
    h, r = 0.0, np.empty(n)
    for t in range(n):
        z = rng.standard_t(6) / np.sqrt(1.5)
        r[t] = np.exp(h / 2) * z
        h = 0.02 + 0.96 * h + 0.12 * (min(z * z, 9) - 1) / 1.4
    return pd.Series(r, pd.bdate_range("2008-01-01", periods=n))


@pytest.fixture(scope="module")
def returns():
    return simulate()


@pytest.fixture(scope="module")
def forecasts(returns):
    return garch.walk_forward(returns, False, 2013)


def test_no_forecast_sees_its_own_day_or_later(returns, forecasts):
    day = pd.Timestamp("2014-06-16")
    shocked = returns.copy()
    shocked.loc[day:] *= 5
    moved = garch.walk_forward(shocked, False, 2013)
    pd.testing.assert_frame_equal(moved.loc[:day], forecasts.loc[:day])
    assert moved["s2"].loc["2014-06-17"] > 1.3 * forecasts["s2"].loc["2014-06-17"]


def test_limits_of_the_right_model_are_broken_as_often_as_promised(returns, forecasts):
    for side in (1, -1):
        t = garch.tails(forecasts, side)
        x = side * returns.reindex(t.index)
        assert 0.012 < (x < -t["v"]).mean() < 0.042
        assert (t["e"] > t["v"]).all()


def test_tails_of_the_symmetric_density():
    f = pd.DataFrame({"s2": [4.0], "nu": [30.0], "lam": [0.0], "mu": [0.0]}, index=[pd.Timestamp("2020-01-01")])
    long, short = garch.tails(f, 1).iloc[0], garch.tails(f, -1).iloc[0]
    assert long["v"] == pytest.approx(short["v"], rel=1e-6)
    assert 1.90 < long["v"] / 2 < 2.02 and 2.33 < long["e"] / 2 < 2.55  # near the normal 1.96 and 2.34


def test_petroleum_report_moves_to_thursday_after_a_monday_holiday():
    days = garch.petroleum_report_days("2018-08-27", "2018-09-14")
    assert [str(d.date()) for d in days] == ["2018-08-29", "2018-09-06", "2018-09-12"]  # Labor Day on 3 September


def test_the_calendar_raises_the_variance_of_its_own_day_only():
    p = np.array([0.0, 0.0, 0.05, 0.98, 0.0, 8.0, 0.0, 0.0, 0.5, 0.4])
    zeros = np.zeros(6)
    r = np.zeros(5)
    plain = garch._filter(p, r, np.zeros(5), zeros, zeros, 1.0)[1]
    eia = zeros.copy()
    eia[2] = 1.0
    report = garch._filter(p, r, np.zeros(5), zeros, eia, 1.0)[1]
    assert report - plain == pytest.approx([0, 0, 0.4, 0, 0, 0], abs=1e-12)
