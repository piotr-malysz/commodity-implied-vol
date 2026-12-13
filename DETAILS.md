# realized-vol-vix: details

The short version is in [README.md](README.md). This file holds the full write-up.

Contents: [What it does](#what-it-does) · [Install](#install) · [Run](#run) · [Test](#test) · [Results for SPY, June 2019 to May 2021](#results-for-spy-june-2019-to-may-2021) · [Related literature](#related-literature) · [References](#references)

Daily OHLC realized volatility estimators for an equity or ETF, compared with VIX implied volatility.

## What it does

- Downloads daily OHLCV for the asset and the VIX close from Yahoo Finance, with a warm-up buffer before the start date and a forward buffer after the end date.
- Adjusts O/H/L/C for dividends with one factor per day, validates OHLC consistency and keeps the unadjusted close for tick-based spreads.
- Optional bid-ask spread correction: `none`, `tick` (tick size / price) or `corwin_schultz` (Corwin and Schultz 2012, with the overnight-gap adjustment). The correction shrinks the high-low range and clips open and close into it, so Garman-Klass variance can never be negative.
- Daily variance estimators: Parkinson, Garman-Klass, Rogers-Satchell, Garman-Klass plus overnight gap; rolling Yang-Zhang.
- Compares VIX with realized volatility over the next 21 sessions (the VIX horizon) and reports the volatility risk premium.
- Fits a log-HAR model with leverage and relative-volume terms (Newey-West t-stats) and evaluates it out of sample with an expanding window and no look-ahead.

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

Without `--start` and `--end` the sample is 2005 to 2024, which gives more than 4,500 out-of-sample forecasts instead of
the 290 of the two years below. Prices are stored in `--cache-dir` (default `data/`) and reused, so reruns see the same
data. The out-of-sample table reports a Diebold-Mariano t against HAR with Newey-West lags equal to the forecast
horizon, because the 5-day targets overlap.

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

Out-of-sample forecasts of mean daily variance over the next 5 sessions (290 forecasts, lower QLIKE is better):

| Model | QLIKE | Mincer-Zarnowitz R² |
|---|---|---|
| Random walk (22-day mean) | 0.438 | 0.27 |
| HAR | 0.307 | 0.39 |
| HAR with leverage and volume | 0.267 | 0.42 |

The Corwin-Schultz estimator is not suitable for SPY: the true spread is about one cent (0.3 bp), far below what daily ranges can resolve, so the default is `--spread-method none`.

## Related literature

- **Range-based estimators.** Parkinson (1980) uses the daily high-low range; Garman and Klass (1980) add the open
  and close; Rogers and Satchell (1991) remove the bias from drift; Yang and Zhang (2000) combine the overnight gap
  with Rogers-Satchell into an estimator that is unbiased with drift and opening jumps. Alizadeh, Brandt and
  Diebold (2002) show that range-based volatility is far more efficient than squared close-to-close returns.
- **Spread correction.** Corwin and Schultz (2012) estimate the bid-ask spread from two days of highs and lows; its
  failure for SPY above is the case they flag, a spread too small for daily ranges to resolve.
- **Forecasting.** The HAR model of Corsi (2009) is the standard benchmark for realized variance; the leverage term
  follows Corsi and Renò (2012). QLIKE is robust to noise in the volatility proxy (Patton 2011), and the
  Diebold-Mariano (1995) test compares the forecasts.
- **VIX against realized volatility.** The gap between implied and realized variance is the variance risk premium;
  Carr and Wu (2009) measure it from option prices, and Bollerslev, Tauchen and Zhou (2009) show that it predicts
  stock returns.

## References

- Alizadeh S., Brandt M. W., Diebold F. X. (2002), Range-based estimation of stochastic volatility models, Journal of
  Finance 57(3), 1047-1091.
- Bollerslev T., Tauchen G., Zhou H. (2009), Expected stock returns and variance risk premia, Review of Financial
  Studies 22(11), 4463-4492.
- Carr P., Wu L. (2009), Variance risk premiums, Review of Financial Studies 22(3), 1311-1341.
- Corsi F. (2009), A simple approximate long-memory model of realized volatility, Journal of Financial Econometrics
  7(2), 174-196.
- Corsi F., Renò R. (2012), Discrete-time volatility forecasting with persistent leverage effect and the link with
  continuous-time volatility modeling, Journal of Business and Economic Statistics 30(3), 368-380.
- Corwin S. A., Schultz P. (2012), A simple way to estimate bid-ask spreads from daily high and low prices, Journal
  of Finance 67(2), 719-760.
- Diebold F. X., Mariano R. S. (1995), Comparing predictive accuracy, Journal of Business and Economic Statistics
  13(3), 253-263.
- Garman M. B., Klass M. J. (1980), On the estimation of security price volatilities from historical data, Journal
  of Business 53(1), 67-78.
- Parkinson M. (1980), The extreme value method for estimating the variance of the rate of return, Journal of
  Business 53(1), 61-65.
- Patton A. J. (2011), Volatility forecast comparison using imperfect volatility proxies, Journal of Econometrics
  160(1), 246-256.
- Rogers L. C. G., Satchell S. E. (1991), Estimating variance from high, low and closing prices, Annals of Applied
  Probability 1(4), 504-512.
- Yang D., Zhang Q. (2000), Drift-independent volatility estimation based on high, low, open, and close prices,
  Journal of Business 73(3), 477-491.
