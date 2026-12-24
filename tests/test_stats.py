import numpy as np
import pandas as pd
import pytest
from scipy import stats as st

from impvol import stats
from impvol.config import SAMPLES, Sample

DAYS = pd.bdate_range("2020-01-01", periods=60)
SAMPLE = Sample(str(DAYS[20].date()), str(DAYS[49].date()), ((str(DAYS[30].date()), str(DAYS[32].date())),))


def test_a_window_belongs_to_a_sample_only_as_a_whole():
    keep = stats.windows(DAYS, 5, SAMPLE)
    assert np.flatnonzero(keep).tolist() == list(range(19, 45))  # sessions 20..24 first, 45..49 last


def test_windows_that_touch_an_episode_can_be_left_out():
    keep = stats.windows(DAYS, 5, SAMPLE, episodes=False)
    assert np.flatnonzero(keep).tolist() == [*range(19, 25), *range(32, 45)]


def test_no_window_belongs_to_both_samples():
    days = pd.bdate_range("2018-06-01", "2019-06-28")
    research, holdout = (stats.windows(days, 21, SAMPLES[n]) for n in ("research", "holdout"))
    assert not (research & holdout).any()
    assert (~research & ~holdout).sum() == 20 + 21  # windows across the new year, and those past the last day


def test_diebold_mariano_sign_and_size():
    rng = np.random.default_rng(0)
    base = rng.exponential(1.0, 2000)
    assert stats.diebold_mariano(base + 0.2 + rng.normal(0, 0.5, 2000), base, lags=5) > 3
    rejected = [abs(stats.diebold_mariano(rng.normal(0, 1, 500), np.zeros(500), 5)) > 1.96 for _ in range(300)]
    assert 0.02 < np.mean(rejected) < 0.09


def test_holm():
    assert stats.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert stats.holm([0.6, 0.9]).max() <= 1.0


def test_block_bootstrap_covers_the_mean_of_a_dependent_series():
    rng = np.random.default_rng(1)
    inside = 0
    for _ in range(100):
        e = rng.standard_normal(620)
        x = np.convolve(e, np.ones(21) / 21, "valid")  # overlapping windows of 21
        lo, hi = stats.interval(stats.bootstrap(np.mean, x, draws=300))
        inside += lo <= 0 <= hi
    assert 78 <= inside <= 97


def test_arrays_are_resampled_together():
    x = np.arange(100.0)
    assert np.ptp(stats.bootstrap(lambda a, b: (b - a).mean(), x, x + 3, block=10, draws=20)) == pytest.approx(0)


def test_fz_loss_is_lowest_at_the_true_tail():
    z = np.random.default_rng(3).standard_normal(400_000)
    v, e = st.norm.ppf(0.025), -st.norm.pdf(st.norm.ppf(0.025)) / 0.025
    best = stats.fz0(z, v, e, 0.025).mean()
    for a, b in ((0.8, 0.8), (1.25, 1.25), (1.0, 1.2), (1.1, 1.0)):
        assert stats.fz0(z, a * v, b * e, 0.025).mean() > best


def test_mean_fz_loss_of_a_true_forecast_is_the_log_of_its_shortfall():
    z = np.random.default_rng(6).standard_normal(1_000_000)
    v, e = st.norm.ppf(0.025), -st.norm.pdf(st.norm.ppf(0.025)) / 0.025
    for unit in (1.0, 100.0):
        loss = stats.fz0(unit * z, unit * v, unit * e, 0.025).mean()
        assert loss == pytest.approx(np.log(unit * -e), abs=0.01)


def test_kupiec():
    hits = np.zeros(1000)
    hits[:25] = 1
    assert stats.kupiec(hits, 0.025) == (0.025, pytest.approx(1.0))
    hits[:50] = 1
    assert stats.kupiec(hits, 0.025)[1] < 0.001
