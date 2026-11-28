# realized-vol

Daily OHLC realized volatility estimators for an equity or ETF, compared with VIX implied volatility.

## What it does

- Downloads daily OHLCV for the asset and the VIX close from Yahoo Finance, with a warm-up buffer before the start date and a forward buffer after the end date.
- Adjusts O/H/L/C for dividends with one factor per day, validates OHLC consistency and keeps the unadjusted close for tick-based spreads.
- Optional bid-ask spread correction: `none`, `tick` (tick size / price) or `corwin_schultz` (Corwin and Schultz 2012, with the overnight-gap adjustment). The correction shrinks the high-low range and clips open and close into it, so Garman-Klass variance can never be negative.
- Daily variance estimators: Parkinson, Garman-Klass, Rogers-Satchell, Garman-Klass plus overnight gap; rolling Yang-Zhang.
- Compares VIX with realized volatility over the next 21 sessions (the VIX horizon) and reports the volatility risk premium.
- Fits a log-HAR model with leverage and relative-volume terms (Newey-West t-stats) and evaluates it out of sample with an expanding window and no look-ahead.
- Tests whether the out-of-sample QLIKE differences are significant with the Diebold-Mariano test (Harvey-Leybourne-Newbold correction for overlapping multi-step forecasts), each model against HAR with leverage and volume.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Run

```bash
realized-vol --ticker SPY --start 2019-06-01 --end 2021-06-01 --cache-dir .cache --output-dir output
```

Outputs `output/report.txt`, `output/results.csv` and `output/realized_vol_vs_vix.png`. Run `realized-vol --help` for all options.

## Test

```bash
pytest
ruff check .
```

The tests use simulated intraday price paths with known volatility and spread, so they run offline.

## Results for SPY, June 2019 to May 2021

| Measure | Value |
|---|---|
| Mean annualized vol, close-to-close | 25.6% |
| Mean annualized vol, Garman-Klass plus overnight | 26.4% |
| VIX above realized vol of the next 21 sessions | 83% of sessions |
| VIX minus forward realized vol, median | 6.9 pp |

Out-of-sample forecasts of mean daily variance over the next 5 sessions (290 forecasts, lower QLIKE is better). The report also prints `dm_t` and `dm_p`, the Diebold-Mariano statistic and p-value against HAR with leverage and volume; these were added after the numbers below and are not shown here:

| Model | QLIKE | Mincer-Zarnowitz R² |
|---|---|---|
| Random walk (22-day mean) | 0.438 | 0.27 |
| HAR | 0.307 | 0.39 |
| HAR with leverage and volume | 0.267 | 0.42 |

The Corwin-Schultz estimator is not suitable for SPY: the true spread is about one cent (0.3 bp), far below what daily ranges can resolve, so the default is `--spread-method none`.
