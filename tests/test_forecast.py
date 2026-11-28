import numpy as np
import pandas as pd
import pytest

from realized_vol.config import Config
from realized_vol.estimators import build_results
from realized_vol.forecast import (
    BASE_FEATURES,
    FULL_FEATURES,
    REFERENCE_MODEL,
    diebold_mariano,
    evaluate_forecasts,
    mincer_zarnowitz_log,
    out_of_sample_har,
    qlike,
)


@pytest.fixture(scope="module")
def results(gbm_frame):
    return build_results(gbm_frame, Config())


def test_out_of_sample_har_has_no_lookahead(results):
    horizon = 5
    cutoff = 600
    base = out_of_sample_har(results, horizon, FULL_FEATURES, min_train=250, refit_every=5)

    shocked = results.copy()
    shocked.iloc[cutoff + 1 :, shocked.columns.get_loc("var_daily")] *= 25
    shocked.iloc[cutoff + 1 :, shocked.columns.get_loc("r_cc")] *= -5
    shocked.iloc[cutoff + 1 :, shocked.columns.get_loc("volume")] *= 10
    moved = out_of_sample_har(shocked, horizon, FULL_FEATURES, min_train=250, refit_every=5)

    pd.testing.assert_series_equal(base.iloc[: cutoff + 1], moved.iloc[: cutoff + 1])
    assert not np.allclose(base.iloc[cutoff + 10 :].dropna(), moved.iloc[cutoff + 10 :].dropna())


def test_out_of_sample_har_waits_for_minimum_training_set(results):
    forecasts = out_of_sample_har(results, 5, BASE_FEATURES, min_train=250, refit_every=5)
    first = forecasts.first_valid_index()
    assert results.index.get_loc(first) >= 250 + 22


def test_har_forecasts_constant_variance_well(results):
    table = evaluate_forecasts(results, horizon=5, min_train=250, refit_every=10)
    assert set(table.index) == {"random walk (22d mean)", "HAR", "HAR + leverage + volume"}
    assert (table["qlike"] < 0.1).all()
    assert np.isnan(table.loc[REFERENCE_MODEL, ["dm_t", "dm_p"]]).all()
    others = table.drop(index=REFERENCE_MODEL)
    assert np.isfinite(others[["dm_t", "dm_p"]].to_numpy()).all()
    assert ((others["dm_p"] >= 0) & (others["dm_p"] <= 1)).all()


def test_qlike_is_zero_for_perfect_forecast():
    x = pd.Series([1.0, 2.0, 3.0])
    assert qlike(x, x) == pytest.approx(0.0)
    assert qlike(x, x * 2) > 0


def test_mincer_zarnowitz_recovers_known_relation():
    rng = np.random.default_rng(1)
    forecast = pd.Series(np.exp(rng.normal(0, 1, 500)))
    realized = np.exp(0.5 + 0.8 * np.log(forecast))
    mz = mincer_zarnowitz_log(forecast, realized)
    assert mz.intercept == pytest.approx(0.5)
    assert mz.slope == pytest.approx(0.8)
    assert mz.r2 == pytest.approx(1.0)


def test_diebold_mariano_detects_a_worse_forecast():
    rng = np.random.default_rng(3)
    base = pd.Series(rng.exponential(1.0, 2000))
    worse = base + 0.2 + rng.normal(0, 0.5, 2000)
    dm = diebold_mariano(worse, base, horizon=5)
    assert dm.mean_diff == pytest.approx(0.2, abs=0.05)
    assert dm.t_stat > 5
    assert dm.p_value < 1e-6
    reverse = diebold_mariano(base, worse, horizon=5)
    assert reverse.t_stat == pytest.approx(-dm.t_stat)


def test_diebold_mariano_size_under_the_null():
    rng = np.random.default_rng(4)
    rejections = 0
    for _ in range(400):
        noise = pd.Series(rng.normal(0, 1, 300)).rolling(5).mean()
        rejections += diebold_mariano(noise, pd.Series(0.0, index=noise.index), horizon=5).p_value < 0.05
    assert 0.02 < rejections / 400 < 0.09


def test_diebold_mariano_handles_degenerate_input():
    x = pd.Series([1.0, 2.0, 3.0])
    assert np.isnan(diebold_mariano(x, x).t_stat)
    assert diebold_mariano(x.iloc[:1], x.iloc[:1]).n == 1
