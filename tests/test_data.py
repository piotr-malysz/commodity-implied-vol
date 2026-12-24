import numpy as np
import pandas as pd
import pytest

from impvol import data
from impvol.config import DATA_END, DATA_START
from impvol.data import adjust_for_dividends, validate_ohlc


def make_frame(rows):
    return pd.DataFrame(
        rows,
        columns=["Open", "High", "Low", "Close", "Volume"],
        index=pd.bdate_range("2020-01-01", periods=len(rows)),
    )


def test_validate_ohlc_drops_inconsistent_sessions():
    frame = make_frame(
        [
            [100, 101, 99, 100.5, 1000],
            [100, 99, 98, 100.5, 1000],
            [-1, 101, 99, 100, 1000],
            [100, 101, 99, 100, 0],
            [100, 101, 99, None, 1000],
        ]
    )
    out = validate_ohlc(frame)
    assert list(out.index) == [frame.index[0]]


def test_validate_ohlc_clips_rounding_noise():
    frame = make_frame([[101.0 + 1e-12, 101.0, 99.0, 100.0, 1000]])
    out = validate_ohlc(frame)
    assert out["Open"].iloc[0] == 101.0


def test_adjust_for_dividends_scales_all_prices_and_keeps_raw_close():
    frame = make_frame([[100, 102, 98, 101, 1000]]).assign(**{"Adj Close": 50.5})
    out = adjust_for_dividends(frame)
    assert out[["Open", "High", "Low", "Close"]].iloc[0].tolist() == pytest.approx([50, 51, 49, 50.5])
    assert out["Close_Unadjusted"].iloc[0] == 101


@pytest.fixture
def snapshots(tmp_path):
    """Snapshots of a fund and its index across the end of the research sample; the index misses one day."""
    days = pd.bdate_range("2018-12-03", "2019-01-31")
    close = 100 * np.exp(np.linspace(0, 0.1, len(days)))
    bars = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1000},
                        index=days.rename("Date"))
    bars.to_csv(tmp_path / f"USO_{DATA_START}_2026-12-01.csv")
    index = pd.DataFrame({"OVXCLS": np.arange(len(days), dtype=float)}, index=days.rename("observation_date"))
    index.loc["2018-12-12"] = np.nan
    index.to_csv(tmp_path / f"OVXCLS_{DATA_START}_{DATA_END}.csv")
    return tmp_path


def test_nothing_after_the_last_day_of_the_sample_is_returned(snapshots):
    out = data.load_market("USO", "2018-12-31", snapshots)
    assert out.index[-1] == pd.Timestamp("2018-12-31")
    assert out["VIX"].max() == 20.0  # the index at 31 December
    assert data.load_market("USO", "2019-01-31", snapshots).index[-1] == pd.Timestamp("2019-01-31")


def test_a_day_without_the_index_stays_empty(snapshots):
    out = data.load_market("USO", "2018-12-31", snapshots)
    assert out.index[out["VIX"].isna()].tolist() == [pd.Timestamp("2018-12-12")]
