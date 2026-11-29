import hashlib
import logging
import re
from pathlib import Path

import pandas as pd

from .config import Config

log = logging.getLogger(__name__)

PRICE_COLUMNS = ["Open", "High", "Low", "Close"]


def download_history(ticker: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    frame = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False)
    if frame.empty:
        raise ValueError(f"No data returned for {ticker} between {start} and {end}")
    frame.index = frame.index.tz_localize(None).normalize()
    frame.index.name = "Date"
    return frame


def load_history(ticker: str, start: str, end: str, cache_dir: Path | None = None) -> pd.DataFrame:
    if cache_dir is None:
        return download_history(ticker, start, end)
    safe_name = re.sub(r"[^A-Za-z0-9]+", "", ticker)
    path = Path(cache_dir) / f"{safe_name}_{start}_{end}.csv"
    if not path.exists():
        frame = download_history(ticker, start, end)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    log.info("Loading %s from snapshot %s (sha256 %s)", ticker, path, digest)
    return pd.read_csv(path, index_col="Date", parse_dates=True)


def adjust_for_dividends(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["Close_Unadjusted"] = frame["Close"]
    if "Adj Close" in frame:
        factor = frame["Adj Close"] / frame["Close"]
        for column in PRICE_COLUMNS:
            out[column] = frame[column] * factor
    return out


def validate_ohlc(frame: pd.DataFrame, tolerance: float = 1e-9) -> pd.DataFrame:
    prices = frame[PRICE_COLUMNS]
    body_high = prices[["Open", "Close"]].max(axis=1)
    body_low = prices[["Open", "Close"]].min(axis=1)
    valid = (
        prices.notna().all(axis=1)
        & (prices > 0).all(axis=1)
        & (prices["High"] >= body_high * (1 - tolerance))
        & (prices["Low"] <= body_low * (1 + tolerance))
        & (frame["Volume"] > 0)
    )
    dropped = frame.index[~valid]
    if len(dropped):
        log.warning("Dropped %d sessions with inconsistent OHLC: %s", len(dropped), list(dropped.date[:5]))
    out = frame.loc[valid].copy()
    out["Open"] = out["Open"].clip(out["Low"], out["High"])
    out["Close"] = out["Close"].clip(out["Low"], out["High"])
    return out


def load_market_data(cfg: Config, cache_dir: Path | None = None) -> pd.DataFrame:
    fetch_start = (pd.Timestamp(cfg.start) - pd.Timedelta(days=cfg.warmup_days)).date().isoformat()
    fetch_end = (pd.Timestamp(cfg.end) + pd.Timedelta(days=cfg.forward_days)).date().isoformat()
    log.info("Loading %s and %s from %s to %s", cfg.ticker, cfg.vix_ticker, fetch_start, fetch_end)

    asset = validate_ohlc(adjust_for_dividends(load_history(cfg.ticker, fetch_start, fetch_end, cache_dir)))
    vix = load_history(cfg.vix_ticker, fetch_start, fetch_end, cache_dir)

    columns = [*PRICE_COLUMNS, "Close_Unadjusted", "Volume"]
    data = asset[columns].join(vix["Close"].rename("VIX"), how="left")
    missing = int(data["VIX"].isna().sum())
    if missing:
        log.warning("VIX is missing for %d %s sessions", missing, cfg.ticker)
    return data
