# realized-vol-vix

How far does VIX sit above the volatility SPY then realizes, and does it improve a volatility forecast built from daily
prices alone?

**Answer: VIX was above the next 21 sessions' realized volatility on 84 % of sessions, by a median 4.3 points. Added to
a HAR model it cuts the loss of five-session variance forecasts by 16 %, more than leverage and volume terms do; over
21 sessions the gain is not significant.** SPY, 2005 to 2024.

## Key results

SPY, January 2005 to December 2024, 5,033 sessions.

| Measure | Result |
|---|---|
| Mean annualized vol: close-to-close / Garman-Klass plus overnight | 19.1 % / 19.4 % |
| VIX above realized vol of the next 21 sessions | 84 % of sessions |
| VIX minus forward realized vol, median | 4.3 pp |
| Log Mincer-Zarnowitz R² for that vol: VIX / best estimate from past prices | 0.55 / 0.46 |

Out-of-sample forecasts of mean daily variance over the next 5 sessions (4,820 forecasts) and the next 21 (4,804). Lower
QLIKE is better; t is Diebold-Mariano against HAR, negative when the model beats it.

| Forecast | QLIKE, 5 sessions | t | QLIKE, 21 sessions | t |
|---|---|---|---|---|
| Random walk (22-day mean) | 0.348 | 6.3 | 0.433 | 3.9 |
| EWMA, 60-day half-life | 0.456 | 5.9 | 0.487 | 2.4 |
| HAR | 0.257 | | 0.334 | |
| HAR with leverage and volume | 0.236 | -4.6 | **0.320** | **-2.5** |
| HAR with VIX | **0.215** | **-5.6** | 0.324 | -0.8 |

- **VIX is no upper bound.** On 20 February 2020 it closed 69 points below the volatility of the next 21 sessions.
- **Two years are too few to tell.** From June 2019 to May 2021 the same model beats HAR by 8 % with t = -0.6 (290
  forecasts), and the median gap is 6.9 points.

The Corwin-Schultz spread estimator does not work for SPY: its true spread of about one cent is far below what daily
ranges can resolve, so the default is no spread correction.

![SPY realized volatility against VIX](results/realized_vol_vs_vix.png)

*SPY realized volatility against VIX, and VIX minus the volatility of the next 21 sessions (`impvol report`, default
settings).*

## How it was done

- **Data:** daily OHLCV and the VIX close from Yahoo Finance, adjusted for dividends with one factor per day and
  checked for OHLC consistency; cached, so reruns see the same prices.
- **Estimators:** Parkinson, Garman-Klass, Rogers-Satchell, Garman-Klass plus overnight gap and rolling Yang-Zhang,
  with an optional bid-ask correction (`tick` or `corwin_schultz`).
- **Forecasts:** a log-HAR on its own, with leverage and relative-volume terms, or with the variance implied by VIX, on
  an expanding window with no look-ahead; next to it a 22-day mean and a 60-day EWMA. Scored by QLIKE and
  Diebold-Mariano with Newey-West lags equal to the horizon.

## More

- [DETAILS.md](DETAILS.md): how to install and run it, every step, all options, the results, limitations, related
  literature and references
- [results/report_5_sessions.txt](results/report_5_sessions.txt) and
  [results/report_21_sessions.txt](results/report_21_sessions.txt): the program's full output for the two horizons

## Data and licence

Prices come from Yahoo Finance at run time and are stored in `--cache-dir` (default `data/`). Code: MIT.
