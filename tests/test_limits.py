import numpy as np
import pandas as pd
import pytest

from impvol import garch, limits
from impvol.config import ALPHA, Sample


@pytest.fixture(scope="module")
def res():
    """Seven years of returns whose volatility the index knows at the previous close, times a constant 1.2."""
    rng = np.random.default_rng(11)
    n = 1800
    ln = np.empty(n + 1)
    ln[0] = 0.0
    for t in range(n):
        ln[t + 1] = 0.98 * ln[t] + 0.1 * rng.standard_normal()
    sigma = 0.015 * np.exp(ln)
    index = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame({"r_cc": sigma[:n] * rng.standard_normal(n), "vix": 120 * np.sqrt(252) * sigma[1:]}, index)


@pytest.fixture(scope="module")
def model(res):
    """In place of the GARCH fit: an EWMA variance and a symmetric density."""
    s2 = (1e4 * res["r_cc"] ** 2).ewm(halflife=20).mean().shift(1).dropna()
    return pd.DataFrame({"s2": s2, "nu": 8.0, "lam": 0.0, "mu": 0.0})


@pytest.fixture(scope="module")
def forecasts(res, model):
    return limits.forecasts(res, model)


def test_first_limit_needs_five_hundred_sessions_of_the_index(res, forecasts):
    assert limits.first_year(res) == 2012
    assert forecasts[limits.IMPLIED, "long"]["v"].first_valid_index() == pd.Timestamp("2012-01-02")


def test_the_implied_limit_keeps_its_promise_and_wins_when_the_index_is_right(res, forecasts):
    t = limits.table({"X": res}, {"X": forecasts}, Sample("2010-01-01", "2030-01-01")).set_index(["side", "model"])
    for side in limits.SIDES:
        row = t.loc[(side, limits.IMPLIED)]
        assert row["breaches"] == pytest.approx(ALPHA, abs=0.012)
        assert row["loss_minus_model"] < 0 and row["loss_minus_rule"] < 0
        assert row["p_rule"] < 0.05


def test_limits_have_no_lookahead(res, model, forecasts):
    day = pd.Timestamp("2014-05-07")
    shocked = res.copy()
    shocked.loc[day:, ["r_cc", "vix"]] *= 4
    moved = limits.forecasts(shocked, model)
    for key, f in forecasts.items():
        pd.testing.assert_frame_equal(moved[key].loc[:day], f.loc[:day])
    assert moved[limits.IMPLIED, "long"]["v"]["2014-05-08"] == pytest.approx(
        4 * forecasts[limits.IMPLIED, "long"]["v"]["2014-05-08"])


def test_an_older_index_moves_the_limit_by_one_day(res, model, forecasts):
    older = limits.forecasts(res, model, extra_lag=1)[limits.IMPLIED, "long"]["v"]
    fresh = forecasts[limits.IMPLIED, "long"]["v"]
    a, b = older.loc["2013-02":"2013-11"], fresh.shift(1).loc["2013-02":"2013-11"]
    assert (a / b).std() < 1e-9  # the same index a day later; only the yearly multiple differs


def test_long_and_short_limits_come_from_their_own_tail():
    z = pd.Series(np.r_[np.full(30, -3.0), np.full(970, 0.5)], pd.bdate_range("2010-01-01", periods=1000))
    long = limits.past_tail(z, [2013]).loc["2013"].iloc[0]
    short = limits.past_tail(-z, [2013]).loc["2013"].iloc[0]
    assert long["v"] == long["e"] == 3.0
    assert short["v"] == short["e"] == 0.5


def test_losses_use_the_day_the_limit_was_set_for(res, model, forecasts):
    d = limits.losses(res, forecasts, Sample("2013-01-01", "2013-12-31"))["short"]
    assert d.index[0] == pd.Timestamp("2013-01-01") and d.index[-1] == pd.Timestamp("2013-12-31")
    assert d["pnl"].iloc[5] == pytest.approx(-100 * res["r_cc"][d.index[5]])


def test_market_model_starts_two_years_before_the_first_limit(res, monkeypatch):
    monkeypatch.setattr(garch, "walk_forward", lambda r, petroleum, first: (len(r), petroleum, first))
    assert limits.market_model(res, True) == (len(res), True, 2010)
