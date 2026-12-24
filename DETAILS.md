# realized-vol-vix: details

The short version is in [README.md](README.md). This file holds the full write-up.

Contents: [What it does](#what-it-does) · [Install](#install) · [Run](#run) · [Test](#test) · [Results for SPY, 2005 to 2024](#results-for-spy-2005-to-2024) · [Limitations](#limitations) · [Related literature](#related-literature) · [References](#references)

Daily OHLC realized volatility estimators for an equity or ETF, compared with VIX implied volatility.

## What it does

- Downloads daily OHLCV for the asset and the VIX close from Yahoo Finance, with a warm-up buffer before the start date and a forward buffer after the end date.
- Adjusts O/H/L/C for dividends with one factor per day, validates OHLC consistency and keeps the unadjusted close for tick-based spreads.
- Optional bid-ask spread correction: `none`, `tick` (tick size / price) or `corwin_schultz` (Corwin and Schultz 2012, with the overnight-gap adjustment). The correction shrinks the high-low range and clips open and close into it, so Garman-Klass variance can never be negative.
- Daily variance estimators: Parkinson, Garman-Klass, Rogers-Satchell, Garman-Klass plus overnight gap; rolling Yang-Zhang.
- Compares VIX with realized volatility over the next 21 sessions (the VIX horizon) and reports the volatility risk premium.
- Fits a log-HAR model with leverage and relative-volume terms (Newey-West t-stats).
- Compares five forecasts out of sample, with an expanding window and no look-ahead: a 22-day mean, a 60-day EWMA, HAR, HAR with leverage and volume, and HAR with VIX. The last one adds the log of the daily variance that the VIX close implies, `ln((VIX / 100)^2 / 252)`; the regression then takes care of the premium in VIX, because it estimates the level and the slope.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Run

```bash
impvol report                                         # SPY and VIX, 2005 to 2024, forecasts for the next 5 sessions
impvol report --har-horizon 21                        # the same for the next 21 sessions, the horizon of VIX
impvol report --start 2019-06-01 --end 2021-06-01     # any other window
```

Outputs `output/report.txt`, `output/results.csv` and `output/realized_vol_vs_vix.png`. Run `impvol report --help` for all options.

Prices are stored in `--cache-dir` (default `data/`) and reused, so reruns see the same data. The out-of-sample table
reports a Diebold-Mariano t against HAR with Newey-West lags equal to the forecast horizon, because targets of several
days overlap.

## Test

```bash
pytest
ruff check .
```

The tests use simulated intraday price paths with known volatility and spread, so they run offline.

## Results for SPY, 2005 to 2024

The numbers come from [results/report_5_sessions.txt](results/report_5_sessions.txt) and
[results/report_21_sessions.txt](results/report_21_sessions.txt).

| Measure | Value |
|---|---|
| Sessions | 5,033 |
| Mean annualized vol, close-to-close | 19.1% |
| Mean annualized vol, Garman-Klass plus overnight | 19.4% |
| Mean VIX | 19.2 |
| VIX above realized vol of the next 21 sessions | 84% of sessions |
| VIX minus forward realized vol, mean / median | 3.5 pp / 4.3 pp |

How well each measure explains the realized volatility of the next 21 sessions, in a log Mincer-Zarnowitz regression
(ideal: intercept 0, slope 1):

| Measure | Intercept | Slope | R² |
|---|---|---|---|
| VIX | -0.35 | 1.03 | 0.55 |
| Yang-Zhang, last 21 sessions | 0.77 | 0.70 | 0.45 |
| Garman-Klass plus overnight, last 21 sessions | 0.75 | 0.70 | 0.46 |
| Close-to-close, last 21 sessions | 0.92 | 0.65 | 0.42 |

VIX is too high by a roughly constant factor, while past volatility overreacts and has to be shrunk towards its mean.

Out-of-sample forecasts of mean daily variance, HAR re-estimated every 5 sessions on all past data (lower QLIKE is
better; t: Diebold-Mariano against HAR, negative when the model beats it; R²: log Mincer-Zarnowitz):

| Model | 5 sessions: QLIKE | t | R² | 21 sessions: QLIKE | t | R² |
|---|---|---|---|---|---|---|
| Random walk (22-day mean) | 0.348 | 6.3 | 0.56 | 0.433 | 3.9 | 0.51 |
| EWMA, 60-day half-life | 0.456 | 5.9 | 0.42 | 0.487 | 2.4 | 0.40 |
| HAR | 0.257 | | 0.64 | 0.334 | | 0.54 |
| HAR with leverage and volume | 0.236 | -4.6 | 0.67 | 0.320 | -2.5 | 0.56 |
| HAR with VIX | 0.215 | -5.6 | 0.70 | 0.324 | -0.8 | 0.58 |

Three checks, all with `evaluate_forecasts`:

- Against HAR with leverage and volume (`reference="HAR + leverage + volume"`), VIX wins at 5 sessions (t = -2.9) and
  ties at 21 (t = 0.2).
- The gain over HAR at 5 sessions holds in both halves (`start`, `end`): t = -3.8 in 2005-2014 and -4.2 in 2015-2024.
- At 21 sessions it is significant in neither half (t = -1.1 and -0.2).

### June 2019 to May 2021: why two years are not enough

The same program on two years around the COVID crash (290 forecasts for the next 5 sessions):

| Measure | June 2019 to May 2021 | 2005 to 2024 |
|---|---|---|
| VIX above realized vol of the next 21 sessions | 83% of sessions | 84% of sessions |
| VIX minus forward realized vol, median | 6.9 pp | 4.3 pp |
| QLIKE, HAR | 0.307 | 0.257 |
| QLIKE, HAR with leverage and volume (t) | 0.267 (-2.9) | 0.236 (-4.6) |
| QLIKE, HAR with VIX (t) | 0.281 (-0.6) | 0.215 (-5.6) |

The short window overstates the usual gap by more than half and cannot tell whether VIX helps.

### Spread correction

The Corwin-Schultz estimator is not suitable for SPY: the true spread is about one cent (0.3 bp), far below what daily ranges can resolve, so the default is `--spread-method none`.

## Limitations

- One market. SPY and VIX say nothing yet about assets whose options are less liquid.
- No holdout: every model was compared on the whole sample. The HAR coefficients never see the future, but the choice of
  models does.
- Windows overlap. The 5,033 sessions hold about 240 separate 21-session windows; the t-statistics allow for the
  overlap, the shares and medians do not.
- Realized variance is itself an estimate from daily open, high, low and close. QLIKE still ranks the forecasts
  correctly when that estimate is unbiased (Patton 2011).
- Cboe calculates VIX until 16:15 New York time and the regular session of SPY ends at 16:00, so the VIX close can hold
  15 minutes of later news. The forecasts are for the sessions after both.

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
- **Implied volatility in the forecast.** Busch, Christensen and Nielsen (2011) add implied volatility to HAR and find
  that it carries information beyond past volatility for exchange rates, stocks and bonds. For the S&P 100, Blair, Poon
  and Taylor (2001) find VIX the most accurate forecast at every horizon from 1 to 20 days. The results above agree at 5
  sessions; at 21 the gain is not significant.
- **VIX against realized volatility.** The gap between implied and realized variance is the variance risk premium;
  Carr and Wu (2009) measure it from option prices, and Bollerslev, Tauchen and Zhou (2009) show that it predicts
  stock returns.

## References

- Alizadeh S., Brandt M. W., Diebold F. X. (2002), Range-based estimation of stochastic volatility models, Journal of
  Finance 57(3), 1047-1091.
- Blair B. J., Poon S.-H., Taylor S. J. (2001), Forecasting S&P 100 volatility: the incremental information content of
  implied volatilities and high-frequency index returns, Journal of Econometrics 105(1), 5-26.
- Bollerslev T., Tauchen G., Zhou H. (2009), Expected stock returns and variance risk premia, Review of Financial
  Studies 22(11), 4463-4492.
- Busch T., Christensen B. J., Nielsen M. Ø. (2011), The role of implied volatility in forecasting future realized
  volatility and jumps in foreign exchange, stock, and bond markets, Journal of Econometrics 160(1), 48-57.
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
