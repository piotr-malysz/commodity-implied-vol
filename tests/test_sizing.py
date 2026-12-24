import numpy as np
import pandas as pd
import pytest

from impvol import sizing
from impvol.config import BOOK, MONTH, Sample


@pytest.fixture(scope="module")
def results():
    """Four funds; the index knows the volatility of the coming days and overstates it by a fifth."""
    rng = np.random.default_rng(2)
    n = 2000
    days = pd.bdate_range("2008-01-01", periods=n)
    out = {}
    for t in BOOK:
        ln = np.zeros(n + 1)
        for i in range(n):
            ln[i + 1] = 0.97 * ln[i] + 0.12 * rng.standard_normal()
        sigma = 0.012 * np.exp(ln)
        r = sigma[:n] * rng.standard_normal(n)
        out[t] = pd.DataFrame({"r_cc": r, "vix": 120 * np.sqrt(252) * sigma[1:]}, days)
    return out


@pytest.fixture(scope="module")
def forecasts(results):
    s2 = {t: (r["r_cc"] ** 2).ewm(halflife=10, min_periods=60).mean() for t, r in results.items()}
    return {(t, 5): pd.DataFrame({sizing.HAR: v, sizing.BOTH: v}) for t, v in s2.items()}


@pytest.fixture(scope="module")
def traded(results, forecasts):
    return sizing.books(results, forecasts)


def test_the_scaled_index_loses_its_bias(results):
    res = results["USO"]
    s2 = sizing.scaled_index(res).dropna()
    truth = (res["vix"] / 120) ** 2 / 252
    assert (s2 / truth[s2.index]).iloc[-200:].mean() == pytest.approx(1.0, abs=0.08)
    assert res.index.get_loc(s2.index[0]) == 500 + MONTH - 1


def test_no_position_uses_later_data(results, forecasts, traded):
    day = results["USO"].index[1300]
    shocked = {t: r.copy() for t, r in results.items()}
    for r in shocked.values():
        r.loc[day:, ["r_cc", "vix"]] *= 3
    moved = sizing.books(shocked, forecasts)
    for key in traded:
        pd.testing.assert_frame_equal(moved[key].loc[: day - pd.Timedelta(days=1)],
                                      traded[key].loc[: day - pd.Timedelta(days=1)])


def test_books_trade_once_a_week_and_pay_for_it(results, forecasts, traded, monkeypatch):
    d = traded["long-only", sizing.IMPLIED]
    assert set(d.index[d["traded"] > 0].dayofweek) == {4}
    monkeypatch.setattr(sizing, "COST", 0.0)
    free = sizing.books(results, forecasts)["long-only", sizing.IMPLIED]
    cost = (free["ret"] - d["ret"]).iloc[1:]
    assert cost.to_numpy() == pytest.approx(5e-4 * d["traded"].shift(1).iloc[1:].to_numpy())


def test_knowing_volatility_keeps_the_book_closer_to_its_target(traded):
    t = sizing.table(traded, Sample("2010-01-01", "2030-01-01")).set_index(["book", "model"])
    for book in ("long-only", "trend"):
        assert t.loc[(book, sizing.IMPLIED), "change"] < 0
    assert t.loc[("long-only", sizing.IMPLIED), "hi90"] < 0


def test_monthly_volatility_of_constant_risk():
    r = pd.Series(np.tile([0.01, -0.01], 300), pd.bdate_range("2010-01-01", periods=600))
    v = sizing.monthly_vol(r)
    assert len(v) == 600 // MONTH
    assert np.exp(v) == pytest.approx(np.full(len(v), 0.01 * np.sqrt(252)))


def test_episodes_are_left_out_day_by_day(traded):
    sample = Sample("2012-01-01", "2013-12-31", (("2012-06-01", "2012-08-31"),))
    d = sizing._in_sample(traded["trend", sizing.RULE], sample, episodes=False)
    assert d.loc["2012-06":"2012-08"].empty and not d.loc["2012-09"].empty
