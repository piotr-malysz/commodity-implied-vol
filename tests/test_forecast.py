import numpy as np
import pandas as pd
import pytest

from impvol import forecast
from impvol.config import Config, Sample
from impvol.estimators import build_results
from impvol.forecast import (
    BASE_FEATURES,
    FULL_FEATURES,
    IV_FEATURES,
    evaluate_forecasts,
    mincer_zarnowitz_log,
    out_of_sample_har,
    qlike,
)


@pytest.fixture(scope="module")
def results(gbm_frame):
    return build_results(gbm_frame, Config())


@pytest.mark.parametrize("features", [FULL_FEATURES, IV_FEATURES])
def test_out_of_sample_har_has_no_lookahead(results, features):
    horizon = 5
    cutoff = 600
    base = out_of_sample_har(results, horizon, features, min_train=250, refit_every=5)

    shocked = results.copy()
    shocked.iloc[cutoff + 1 :, shocked.columns.get_loc("var_daily")] *= 25
    shocked.iloc[cutoff + 1 :, shocked.columns.get_loc("r_cc")] *= -5
    shocked.iloc[cutoff + 1 :, shocked.columns.get_loc("volume")] *= 10
    shocked.iloc[cutoff + 1 :, shocked.columns.get_loc("vix")] *= 3
    moved = out_of_sample_har(shocked, horizon, features, min_train=250, refit_every=5)

    pd.testing.assert_series_equal(base.iloc[: cutoff + 1], moved.iloc[: cutoff + 1])
    assert not np.allclose(base.iloc[cutoff + 10 :].dropna(), moved.iloc[cutoff + 10 :].dropna())


def test_out_of_sample_har_waits_for_minimum_training_set(results):
    forecasts = out_of_sample_har(results, 5, BASE_FEATURES, min_train=250, refit_every=5)
    first = forecasts.first_valid_index()
    assert results.index.get_loc(first) >= 250 + 22


def test_har_forecasts_constant_variance_well(results):
    table = evaluate_forecasts(results, horizon=5, min_train=250, refit_every=10)
    assert set(table.index) == {
        "random walk (22d mean)",
        "EWMA (60d half-life)",
        "HAR",
        "HAR + leverage + volume",
        "HAR + implied",
    }
    assert (table["qlike"] < 0.1).all()


def test_implied_volatility_helps_when_it_knows_the_next_days():
    rng = np.random.default_rng(3)
    n, horizon = 1500, 5
    sigma = 0.01 * np.exp(0.5 * np.repeat(rng.standard_normal(n // 25 + 1), 25)[: n + horizon])
    next_days = np.lib.stride_tricks.sliding_window_view(sigma[1:] ** 2, horizon).mean(axis=1)
    frame = pd.DataFrame(
        {
            "var_daily": sigma[:n] ** 2 * rng.chisquare(5, n) / 5,
            "r_cc": sigma[:n] * rng.standard_normal(n),
            "volume": np.exp(rng.normal(15, 0.3, n)),
            "vix": 100 * np.sqrt(252 * next_days[:n]),
        },
        index=pd.bdate_range("2010-01-01", periods=n),
    )
    table = evaluate_forecasts(frame, horizon, min_train=250, refit_every=10)
    assert table.loc["HAR + implied", "qlike"] < 0.5 * table.loc["HAR", "qlike"]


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


def test_diebold_mariano_sign_and_size():
    import numpy as np
    import pandas as pd

    from impvol.forecast import diebold_mariano

    rng = np.random.default_rng(0)
    idx = pd.RangeIndex(2000)
    base = pd.Series(rng.exponential(1.0, 2000), index=idx)
    worse = base + 0.2 + pd.Series(rng.normal(0, 0.5, 2000), index=idx)
    t, p = diebold_mariano(worse, base, lags=5)
    assert t > 3 and p < 0.01
    zero = pd.Series(np.zeros(500))
    rejections = [diebold_mariano(pd.Series(rng.normal(0, 1, 500)), zero, 5)[1] < 0.05 for _ in range(300)]
    assert 0.02 < np.mean(rejections) < 0.09


def test_study_models_learn_from_the_same_days(results):
    late = results.copy()
    late.iloc[:700, late.columns.get_loc("vix")] = np.nan  # the index starts later than the prices
    f = forecast.study({"X": late}, horizons=(5,))["X", 5]
    first = {m: late.index.get_loc(f[m].first_valid_index()) for m in ("HAR", "HAR + implied")}
    assert first["HAR"] == first["HAR + implied"] >= 700 + 500


def test_study_table_compares_every_model_on_the_same_days(results):
    f = forecast.study({"X": results}, horizons=(5,))
    end = str(results.index[1200].date())
    t = forecast.table(f, Sample("2010-01-01", end)).set_index("model")
    assert t["days"].nunique() == 1
    assert t.loc["HAR + implied", "bp_over_ewma_lo90"] < t.loc["HAR + implied", "bp_over_ewma"]
    assert np.isnan(t.loc["HAR", "t"])


def test_utility_is_highest_with_perfect_foresight():
    x = pd.Series([1.0, 2.0, 0.5])
    assert forecast.utility(x, x).tolist() == pytest.approx([400.0] * 3)
    assert (forecast.utility(x, 1.5 * x) < 400).all() and (forecast.utility(x, 0.7 * x) < 400).all()
