import numpy as np
import pandas as pd
import pytest

from impvol import premium
from impvol.config import Config, Sample
from impvol.estimators import build_results
from impvol.stats import windows


@pytest.fixture(scope="module")
def res(gbm_frame):
    frame = gbm_frame.copy()
    frame["VIX"] = 1.2 * 100 * 0.01 * np.sqrt(252)  # 20% above the simulated volatility of 1% a day
    return build_results(frame, Config())


def test_premium_of_an_index_twenty_percent_too_high(res):
    t = premium.table({"X": res}, Sample("2010-01-01", "2030-01-01")).iloc[0]
    assert t["lo90"] < t["log_ratio"] < t["hi90"] < 0
    assert t["implied_over_realized"] == pytest.approx(0.2, abs=0.05)
    assert t["implied_above_share"] > 0.85


def test_only_windows_of_the_sample_count(res):
    end = res.index[800]
    sample = Sample("2010-01-01", str(end.date()))
    t = premium.table({"X": res}, sample).iloc[0]
    cut = premium.table({"X": res.loc[:end].copy()}, sample).iloc[0]
    assert t["days"] == windows(res.index, 21, sample).sum() == 800 - 21 + 1
    pd.testing.assert_series_equal(t, cut)
