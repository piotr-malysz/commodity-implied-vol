import numpy as np
import pandas as pd
import pytest

from impvol import protection
from impvol.config import Sample

ALWAYS = Sample("2000-01-01", "2060-01-01")


def constant_volatility(sigma=0.40, index=40.0, n=6000, drift=0.0, seed=4):
    r = sigma / np.sqrt(252) * np.random.default_rng(seed).standard_normal(n) + drift
    return pd.DataFrame({"r_cc": r, "vix": index}, pd.bdate_range("2001-01-01", periods=n))


def test_put_price():
    assert protection.put_price(1.0, 0.2, 1.0) == pytest.approx(0.0796557, abs=1e-6)  # at the money: 2 N(sd / 2) - 1
    z = np.random.default_rng(0).standard_normal(400_000)
    sd = 0.4 * np.sqrt(21 / 252)
    simulated = np.maximum(0.9 - np.exp(sd * z - sd**2 / 2), 0).mean()
    assert protection.put_price(0.9, 0.4, 21 / 252) == pytest.approx(simulated, rel=0.02)


def test_a_fairly_priced_put_neither_gains_nor_loses():
    t = protection.table({"X": constant_volatility()}, ALWAYS).set_index("put")
    for put in ("90%", "one deviation below"):
        assert t.loc[put, "lo90"] < 0 < t.loc[put, "hi90"]


def test_a_put_priced_far_above_what_follows_loses():
    t = protection.table({"X": constant_volatility(sigma=0.25, index=40.0)}, ALWAYS).set_index("put")
    assert t.loc["90%", "hi90"] < 0
    assert t.loc["90%, dearer by 10% in volatility", "net_pp"] < t.loc["90%", "net_pp"]


def test_a_put_one_deviation_below_pays_out_as_often_in_calm_and_wild_markets():
    share = [protection.table({"X": constant_volatility(sigma=v / 100, index=v)}, ALWAYS).set_index("put").loc[
        "one deviation below", "pays_out_share"] for v in (12.0, 48.0)]
    assert share[0] == pytest.approx(share[1], abs=0.03)
    assert 0.12 < share[0] < 0.20  # the normal tail beyond one deviation is 16%


def test_a_trend_in_the_price_does_not_count():
    flat = protection.outcomes(constant_volatility(), ALWAYS)
    rising = protection.outcomes(constant_volatility(drift=0.002), ALWAYS)
    pd.testing.assert_frame_equal(flat, rising)
    assert flat["fund"].mean() == pytest.approx(0, abs=1e-12)


def test_the_put_lowers_the_shortfall():
    t = protection.table({"X": constant_volatility()}, ALWAYS).iloc[0]
    assert 0.4 < t["equal_position"] < 1
    assert t["shortfall_put_pct"] < 10 + t["price_pct"] + 1.5  # at most the strike, the price paid and a little noise


def test_shortfall_is_the_mean_of_the_worst_five_percent():
    x = np.arange(100.0) - 50
    assert protection.shortfall(x) == pytest.approx(48.0)  # -50 .. -46


def test_thirds_of_the_research_sample_carry_over():
    res = constant_volatility(n=1500)
    res["vix"] = np.linspace(20, 60, len(res))
    har = pd.DataFrame({"HAR": 0.4**2 / 252}, res.index)
    t, _ = protection.by_price({"X": res}, {("X", 21): har}, ALWAYS)
    assert t["days"].max() - t["days"].min() <= 1
    again, used = protection.by_price({"X": res}, {("X", 21): har}, ALWAYS, cuts={"X": [-9.0, -8.0]})
    assert used == {"X": [-9.0, -8.0]}
    assert again.set_index("index_against_forecast").loc["high", "days"] == t["days"].sum()
