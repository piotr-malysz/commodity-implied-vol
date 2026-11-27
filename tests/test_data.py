import pandas as pd
import pytest

from realized_vol.data import adjust_for_dividends, validate_ohlc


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
