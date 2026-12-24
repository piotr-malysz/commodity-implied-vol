import json

import numpy as np
import pandas as pd
import pytest

from impvol import config, guard, limits, study
from impvol.config import DATA_END, DATA_START, MARKETS, Sample
from impvol.limits import IMPLIED


def tables(p_oil_long=0.001, p_old=0.001):
    """Hand-made tables in which every hypothesis holds, apart from the chosen p-values."""
    premium = pd.DataFrame({"market": ["USO", "GLD"], "log_ratio": -0.4, "lo90": -0.5, "hi90": [-0.3, -0.2]})
    forecasts = pd.DataFrame([{"market": m, "horizon": h, "model": "HAR + implied", "against_har": -0.1,
                               "p_one_sided": 0.3 if m == "UNG" else 0.004} for m in ("USO", "GLD", "UNG")
                              for h in (5, 21)])
    rows = [{"market": m, "side": s, "model": IMPLIED, "index_age": age, "loss_minus_model": -0.05,
             "p_model": 0.001} for m in ("USO", "GLD") for s in limits.SIDES for age in ("same day", "one day older")]
    lim = pd.DataFrame(rows)
    oil_long = (lim["market"] == "USO") & (lim["side"] == "long")
    lim.loc[oil_long & (lim["index_age"] == "same day"), "p_model"] = p_oil_long
    lim.loc[oil_long & (lim["index_age"] == "one day older"), "p_model"] = p_old
    sizing = pd.DataFrame({"book": ["long-only", "trend"], "model": "implied", "change": -0.05, "lo90": -0.08,
                           "hi90": [-0.02, 0.01]})
    puts = pd.DataFrame({"market": ["USO", "GLD"], "put": "90%", "net_pp": [0.3, -0.1], "lo90": [0.1, -0.2],
                         "hi90": [0.5, 0.1]})
    out = {"premium": premium, "forecasts": forecasts, "limits": lim, "sizing": sizing, "protection": puts}
    return {k: v.assign(version="all") for k, v in out.items()}


def verdict(t, hypothesis):
    v = study.verdicts(t)
    return v[v["hypothesis"] == hypothesis].set_index("test")["holds"].to_dict()


def test_verdicts_follow_the_rules():
    t = tables()
    assert verdict(t, "H1") == {"Oil": True, "Gold": True}
    assert all(verdict(t, "H2").values()) and all(verdict(t, "H2 control").values())
    assert all(verdict(t, "H3").values())
    assert verdict(t, "H4") == {"long-only book": True, "trend book": False}
    assert verdict(t, "H5") == {"Oil": True, "Gold": False}


def test_a_limit_must_also_win_with_the_older_index():
    assert verdict(tables(p_old=0.2), "H3")["Oil, long"] is False
    assert verdict(tables(p_oil_long=0.2), "H3")["Oil, long"] is False


def test_h2_is_adjusted_for_four_tests():
    t = tables()
    t["forecasts"]["p_one_sided"] = [0.02, 0.001, 0.001, 0.03, 0.3, 0.3]
    assert verdict(t, "H2") == {"Oil, 5 sessions": True, "Oil, 21 sessions": True, "Gold, 5 sessions": True,
                                "Gold, 21 sessions": True}
    t["forecasts"]["p_one_sided"] = [0.02, 0.02, 0.02, 0.02, 0.3, 0.3]
    assert not any(verdict(t, "H2").values())


@pytest.fixture
def small_study(tmp_path, monkeypatch):
    """Snapshots of five simulated years for every market, short samples and an instant market model."""
    rng = np.random.default_rng(8)
    days = pd.bdate_range("2010-01-01", "2016-12-30")
    n = len(days)
    ln = np.zeros(n)
    for i in range(1, n):
        ln[i] = 0.97 * ln[i - 1] + 0.1 * rng.standard_normal()
    for j, (ticker, market) in enumerate(MARKETS.items()):
        sigma = 0.012 * np.exp(ln)
        r = sigma * np.random.default_rng(j).standard_normal(n)
        close = 50 * np.exp(np.cumsum(r))
        wide = 0.8 * sigma * (1 + 0.3 * rng.random(n))
        bars = pd.DataFrame({"Open": close * np.exp(-0.5 * r)}, index=days.rename("Date"))
        bars["Close"] = close
        bars["High"] = bars[["Open", "Close"]].max(axis=1) * np.exp(wide / 2)
        bars["Low"] = bars[["Open", "Close"]].min(axis=1) * np.exp(-wide / 2)
        bars["Volume"] = rng.integers(1000, 2000, n)
        bars.to_csv(tmp_path / f"{ticker}_{DATA_START}_2026-12-01.csv")
        index = pd.DataFrame({market.index: 115 * np.sqrt(252) * sigma}, index=days.rename("observation_date"))
        index.to_csv(tmp_path / f"{market.index}_{DATA_START}_{DATA_END}.csv")
    monkeypatch.setitem(config.SAMPLES, "research", Sample(DATA_START, "2014-12-31"))
    monkeypatch.setitem(config.SAMPLES, "holdout", Sample("2015-01-01", "2016-12-30", (("2016-03-01", "2016-04-30"),)))
    monkeypatch.setattr(limits, "market_model", lambda res, petroleum: pd.DataFrame(
        {"s2": (1e4 * res["r_cc"] ** 2).ewm(halflife=20).mean().shift(1), "nu": 8.0, "lam": 0.0, "mu": 0.0}).dropna())
    return tmp_path


def test_the_whole_study_runs_and_the_holdout_only_once(small_study):
    out = small_study / "results"
    folder = study.run("research", cache_dir=small_study, results=out)
    first = {p.name: p.read_bytes() for p in folder.iterdir()}
    study.run("research", cache_dir=small_study, results=out)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == first  # the same numbers on every run

    study.run("holdout", cache_dir=small_study, results=out)
    assert guard.marker("holdout", out).exists()
    with pytest.raises(guard.AlreadyScored):
        study.run("holdout", cache_dir=small_study, results=out)

    t = {p.stem: pd.read_csv(p) for p in (out / "holdout").glob("*.csv")}
    assert set(t["verdicts"]["version"]) == {"all", "without episodes"}
    assert set(t["verdicts"]["hypothesis"]) == {"H1", "H2", "H2 control", "H3", "H4", "H5"}
    lim = t["limits"].query("version == 'all' and index_age == 'same day'")
    assert set(lim["days"]) == {len(pd.bdate_range("2015-01-01", "2016-12-30"))}
    without = t["limits"].query("version == 'without episodes' and index_age == 'same day'")
    assert set(without["days"]) == {len(pd.bdate_range("2015-01-01", "2016-12-30"))
                                    - len(pd.bdate_range("2016-03-01", "2016-04-30"))}
    years = t["by_year"].query("hypothesis == 'H3' and test == 'Oil, long'")
    whole = lim.query("market == 'USO' and side == 'long' and model == 'implied'").iloc[0]
    assert years["year"].tolist() == [2015, 2016] and years["days"].sum() == whole["days"]
    mean = (years["estimate"] * years["days"]).sum() / whole["days"]
    assert mean == pytest.approx(whole["loss_minus_model"], abs=1e-5)
    cuts = json.loads((out / "research" / "cuts.json").read_text())
    assert set(cuts) == {"USO", "GLD"}


def test_a_failed_run_does_not_spend_the_holdout(small_study, monkeypatch):
    out = small_study / "results"
    study.run("research", cache_dir=small_study, results=out)
    monkeypatch.setattr(study, "compute", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        study.run("holdout", cache_dir=small_study, results=out)
    guard.require_unscored("holdout", results=out)
