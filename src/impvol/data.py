"""Daily bars from Yahoo Finance and volatility indexes from FRED, kept as snapshots for identical reruns."""
import hashlib
import logging
import re
import urllib.request
from pathlib import Path

import pandas as pd

from . import guard
from .config import DATA, DATA_END, DATA_START, MARKETS, Config

log = logging.getLogger(__name__)

PRICE_COLUMNS = ["Open", "High", "Low", "Close"]
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={start}&coed={end}"
HOLDOUT_INDEXES = ("OVX", "GVZ")  # their closes from 2019 on are the holdout


def download_history(ticker: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    frame = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False)
    if frame.empty:
        raise ValueError(f"No data returned for {ticker} between {start} and {end}")
    frame.index = frame.index.tz_localize(None).normalize()
    frame.index.name = "Date"
    return frame


def _history_path(ticker: str, start: str, end: str, cache_dir: Path) -> Path:
    return Path(cache_dir) / f"{re.sub(r'[^A-Za-z0-9]+', '', ticker)}_{start}_{end}.csv"


def load_history(ticker: str, start: str, end: str, cache_dir: Path | None = None) -> pd.DataFrame:
    if cache_dir is None:
        return download_history(ticker, start, end)
    path = _history_path(ticker, start, end, cache_dir)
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


def index_path(series: str, cache_dir: Path = DATA) -> Path:
    return Path(cache_dir) / f"{series}_{DATA_START}_{DATA_END}.csv"


def load_index(series: str, cache_dir: Path = DATA) -> pd.Series:
    """Closes of a Cboe volatility index from FRED, in points; days without a value are dropped."""
    path = index_path(series, cache_dir)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = FRED.format(series=series, start=DATA_START, end=DATA_END)
        with urllib.request.urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    return pd.to_numeric(pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna()


def _day_after(day: str) -> str:
    return (pd.Timestamp(day) + pd.Timedelta(days=1)).date().isoformat()


def load_market(ticker: str, end: str, cache_dir: Path = DATA) -> pd.DataFrame:
    """Bars of one fund with the close of its volatility index (column VIX), nothing after ``end``.

    The cut comes before any calculation, so a run on the research sample cannot see the holdout."""
    fund = validate_ohlc(adjust_for_dividends(load_history(ticker, DATA_START, _day_after(DATA_END), cache_dir)))
    index = load_index(MARKETS[ticker].index, cache_dir)
    data = fund[[*PRICE_COLUMNS, "Close_Unadjusted", "Volume"]].loc[:end]
    return data.join(index.loc[:end].rename("VIX"), how="left")


def snapshots(cache_dir: Path = DATA) -> pd.DataFrame:
    """Every file the study reads: first and last day, rows and SHA-256. Downloads what is missing."""
    rows = []
    for ticker in MARKETS:
        load_history(ticker, DATA_START, _day_after(DATA_END), cache_dir)
        rows.append((ticker, "Yahoo Finance", _history_path(ticker, DATA_START, _day_after(DATA_END), cache_dir)))
    for series in sorted({m.index for m in MARKETS.values()}):
        load_index(series, cache_dir)
        rows.append((series, "FRED", index_path(series, cache_dir)))
    table = []
    for name, source, path in rows:
        days = pd.read_csv(path, index_col=0, parse_dates=True).dropna(how="all").index
        table.append({"series": name, "source": source, "first": days[0].date(), "last": days[-1].date(),
                      "rows": len(days), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return pd.DataFrame(table)


def load_market_data(cfg: Config, cache_dir: Path | None = None) -> pd.DataFrame:
    """Data of the one-ticker report; both series come from Yahoo Finance."""
    fetch_start = (pd.Timestamp(cfg.start) - pd.Timedelta(days=cfg.warmup_days)).date().isoformat()
    fetch_end = (pd.Timestamp(cfg.end) + pd.Timedelta(days=cfg.forward_days)).date().isoformat()
    if cfg.vix_ticker.lstrip("^").upper() in HOLDOUT_INDEXES:
        guard.require_open(fetch_end)
    log.info("Loading %s and %s from %s to %s", cfg.ticker, cfg.vix_ticker, fetch_start, fetch_end)

    asset = validate_ohlc(adjust_for_dividends(load_history(cfg.ticker, fetch_start, fetch_end, cache_dir)))
    vix = load_history(cfg.vix_ticker, fetch_start, fetch_end, cache_dir)

    columns = [*PRICE_COLUMNS, "Close_Unadjusted", "Volume"]
    data = asset[columns].join(vix["Close"].rename("VIX"), how="left")
    missing = int(data["VIX"].isna().sum())
    if missing:
        log.warning("VIX is missing for %d %s sessions", missing, cfg.ticker)
    return data
