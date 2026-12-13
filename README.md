# realized-vol-vix

How far does VIX sit above the volatility SPY then realizes, and how well do daily OHLC range estimators and a HAR
model forecast that volatility?

**Answer: VIX was above the next 21 sessions' realized volatility on 83 % of sessions, by a median 6.9 points; a
log-HAR with leverage and volume terms gave the best out-of-sample variance forecast.** SPY, June 2019 to May 2021.

## Key results

SPY, June 2019 to May 2021; out-of-sample forecasts of mean daily variance over the next 5 sessions (290 forecasts,
lower QLIKE is better).

| Measure | Result |
|---|---|
| Mean annualized vol: close-to-close / Garman-Klass plus overnight | 25.6 % / 26.4 % |
| VIX above realized vol of the next 21 sessions | 83 % of sessions |
| VIX minus forward realized vol, median | 6.9 pp |
| QLIKE: random walk (22-day mean) / HAR / HAR with leverage and volume | 0.438 / 0.307 / **0.267** |
| Mincer-Zarnowitz R², same order | 0.27 / 0.39 / **0.42** |

The Corwin-Schultz spread estimator does not work for SPY: its true spread of about one cent is far below what daily
ranges can resolve, so the default is no spread correction.

## How it was done

- **Data:** daily OHLCV and the VIX close from Yahoo Finance, adjusted for dividends with one factor per day and
  checked for OHLC consistency; cached, so reruns see the same prices.
- **Estimators:** Parkinson, Garman-Klass, Rogers-Satchell, Garman-Klass plus overnight gap and rolling Yang-Zhang,
  with an optional bid-ask correction (`tick` or `corwin_schultz`).
- **Forecasts:** a log-HAR with leverage and relative-volume terms on an expanding window with no look-ahead, scored
  by QLIKE and Diebold-Mariano with Newey-West lags equal to the horizon.

## More

- [DETAILS.md](DETAILS.md): every step, all options, the results, related literature and references

## Quick start

```bash
pip install -e ".[dev]"
realized-vol --ticker SPY --start 2019-06-01 --end 2021-06-01 --cache-dir .cache --output-dir output
pytest && ruff check .                         # offline, on simulated intraday paths
```

Without `--start` and `--end` the sample is 2005 to 2024, more than 4,500 out-of-sample forecasts.

## Data and licence

Prices come from Yahoo Finance at run time and are stored in `--cache-dir` (default `data/`). Code: MIT.
