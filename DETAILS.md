# commodity-implied-vol: details

The short version is in [README.md](README.md). This file holds the full write-up.

Contents: [Data](#data) · [Hypotheses and decision rules](#hypotheses-and-decision-rules) · [Method](#method) · [Results](#results) · [SPY and VIX, the reference](#spy-and-vix-the-reference) · [Limitations](#limitations) · [Usage](#usage)

Options carry the market's own forecast of volatility. Cboe turns the options on two funds into indexes: OVX for oil (USO)
and GVZ for gold (GLD). The study asks which decisions of a commodity portfolio manager they improve: the forecast of
risk, the limits of positions, their size, or the choice of protection.

## Data

| Series | What it is | Source |
|---|---|---|
| OVX, GVZ | volatility of the next 30 calendar days implied by options on USO and GLD; from 10 May 2007 and 3 June 2008 | Cboe, through FRED |
| USO, GLD | the funds behind the two indexes: WTI futures and gold bullion | Yahoo Finance |
| BNO, UGA, UNG, SLV | Brent, gasoline, natural gas, silver: do OVX and GVZ reach further than their own fund? | Yahoo Finance |
| SPY, VIX | a reference with a known answer | Yahoo Finance, FRED |

- **Funds instead of futures.** The indexes price options on the funds, and both close at about the same time, while
  futures settle hours earlier. The funds are free and anyone can download the same numbers. The roll-adjusted futures of
  [egarch-x-skewt](https://github.com/piotr-malysz/egarch-x-skewt) and
  [commodity-vol-targeting](https://github.com/piotr-malysz/commodity-vol-targeting) are not used: on 5 December 2026
  their author [took the file out](https://github.com/ArturSepp/TrendFollowingSystems/blob/main/CHANGELOG.md) of his
  repository and now asks users for their own licensed copy.
- **Snapshots.** Prices are adjusted for splits and dividends. Every file is stored on the first download and its SHA-256
  is in [results/data.csv](results/data.csv). Nothing is redistributed: the index values are Cboe's.
- **Checks.** From 2019 all seven funds have the same 1,989 sessions, no duplicates, no empty bars, and a value of the
  index on every one of them. In BNO 27 early sessions without trading are dropped.

## Hypotheses and decision rules

Written down on the research sample and committed before the holdout was read. The research sample ends on 31 December
2018. The holdout runs from January 2019 to November 2026 and is scored once: the code refuses a second run and
[results/.scored_holdout](results/.scored_holdout) records the commit and the time. A window of several sessions belongs
to a sample only if all of it does.

| | Hypothesis | It holds if | Power |
|---|---|---|---|
| H1 | Options are dear: mean ln(realized / implied variance) over the next 21 sessions is below zero | the 90% block bootstrap interval is below zero | near 100% |
| H2 | The index improves a HAR forecast of variance over the next 5 and 21 sessions | QLIKE is lower, one-sided Diebold-Mariano test at 5% after Holm over the four tests | oil 100% and 95%, gold 100% and 58% |
| H3 | A one-day limit set from the index beats the GARCH of egarch-x-skewt | the joint loss of VaR and expected shortfall is lower, same test, four tests; and also with the index one day older | oil long 73%, short 29%; gold long 81%, short 95% |
| H4 | Positions sized by the index keep a book closer to its risk target than the 60-day rule | the 90% interval of the change in volatility of volatility is below zero | long-only 100%, trend 81% |
| H5 | A put is better than a smaller position with the same expected shortfall | the 90% interval of the put's payout minus its price is above zero | oil 9%, gold 0% |

Power is the chance to pass if the effect is as large as in the research sample, before Holm, so it is an upper bound. H5
is not expected to hold; the question is how much a put costs. As a control, OVX should not improve the forecast of
natural gas.

A use is recommended only if its tests hold on the holdout; where the second version below disagrees, the answer says so.

Four points were settled in advance:

1. **Extreme episodes.** The holdout contains the pandemic and the oil supply shock that began with the hostilities in the
   Middle East on 28 February 2026, described in notes by Federal Reserve staff as the largest in history
   ([3 September 2026](https://www.federalreserve.gov/econres/notes/feds-notes/revisiting-the-forecasting-potential-of-futures-prices-20260903.html),
   [9 October 2026](https://www.federalreserve.gov/econres/notes/feds-notes/convenience-yields-risk-premiums-and-the-interpretation-of-oil-futures-prices-during-geo-conflict-20261009.html)).
   The main result includes both. A second version leaves out March to June 2020 and everything from 28 February 2026.
2. **Thirty days against one.** The indexes look a month ahead, a limit one day. The scale and the tail that turn one into
   the other come from past data only.
3. **Closing times.** The index can close a few minutes after the fund, so H3 must also hold with an index one day older.
4. **What was known before.** A preprint reports gold forecasts with GVZ for 2021 to 2026: a higher out-of-sample R², not
   significantly ([Hysa 2026](https://doi.org/10.2139/ssrn.6978741), not read in full). The holdout is therefore not
   completely blind for gold.

## Method

**Forecasts.** The target is the mean daily variance, Garman-Klass plus the overnight gap, over the next 5 or 21 sessions.
HAR regresses its log on the variance of the last day, week and month; "HAR + implied" adds the log of the variance that
the index implies, so the regression itself takes out the premium. Both are re-estimated every 21 sessions on all past
days that have an index, at least 500. Newey-West lags equal the horizon. The value in basis points is the yearly utility
of an investor who holds risk constant (Bollerslev, Hood, Huss and Pedersen 2018).

**Limits.** The limit of a position is the expected shortfall of its worst 2.5% of days, for the next session, long and
short apart:

| Limit | Volatility | Multiple |
|---|---|---|
| 60-day rule | EWMA with a half-life of 60 sessions | normal |
| Market model | the robust EGARCH of egarch-x-skewt with its calendar of weekends and EIA reports | Hansen's skewed t, skewness follows the 12-month trend |
| Implied | yesterday's index as a daily volatility | average of the market's own past worst 2.5% of days, in units of the index |
| Market model + implied | both, weighted by their past fit | as for implied |

Everything is set each January on past data. Limits are compared by the loss of Fissler and Ziegel (2016). For a limit
that keeps its promise the mean loss is the mean log of the expected shortfall, so a loss lower by 0.03 is worth as much as
a limit 3% tighter with the same safety. The market model is taken over from egarch-x-skewt; its limits for USO and GLD
to 2018 agree with the original within 0.3%.

**Position sizes.** Two books of USO, BNO, UGA and GLD, the funds whose forecasts the index improves in the research sample:
long-only, and trend (the sign of the past year's return). Each position is 40% / volatility / number of funds, set on
the last session of the week, 5 bp per unit traded. The index is scaled by the ratio of realized to implied variance in the
past. Volatility of volatility is the standard deviation of the log of the book's volatility over blocks of 21
sessions. Even a perfect forecast leaves about 0.15, the noise of measuring volatility from 21 days.

**Protection.** Every session a holder of the fund either buys a put struck at 90% of the price for the next 21 sessions or
holds the smaller position that has the same expected shortfall (worst 5% of outcomes). The drift of the sample is taken
out; without it the smaller position costs nothing, so the put has to pay out more than its price. The price is Black-76
at the index, one volatility for every strike and no trading cost. Real puts this far below the price are dearer, so the
test leans towards the put.

## Results

The holdout has not been scored yet. Research sample, May 2007 to December 2018:

| | Oil | Gold |
|---|---|---|
| H1: index above the volatility that followed, geometric mean | 19% | 23% |
| H1: mean ln(realized / implied variance), 90% interval | -0.35 (-0.42 to -0.28) | -0.42 (-0.49 to -0.35) |
| H2: QLIKE against HAR, 5 sessions | -14% (t = -5.4) | -14% (t = -4.5) |
| H2: QLIKE against HAR, 21 sessions | -14% (t = -3.4) | -14% (t = -1.9) |
| H3: loss against the market model, long | -0.040 (t = -2.3) | -0.139 (t = -2.5) |
| H3: loss against the market model, short | -0.016 (t = -1.1) | -0.076 (t = -3.3) |
| H5: put minus smaller position, pp of the price in 21 sessions | +0.11 (-0.31 to +0.62) | -0.07 (-0.14 to 0.00) |

H4: volatility of volatility falls from 0.26 to 0.19 in the long-only book and from 0.40 to 0.35 in the trend book. OVX
does not improve the forecast of natural gas (t = -0.2 and -0.1). All tables are in [results/research](results/research).

## SPY and VIX, the reference

The repository started as a comparison of VIX with the volatility of SPY, and that program is still here as
`impvol report`. It estimates daily variance from open, high, low and close (Parkinson, Garman-Klass, Rogers-Satchell,
Garman-Klass plus the overnight gap, Yang-Zhang, with an optional correction for the bid-ask spread), compares it with the
index and tests forecasts out of sample. For SPY from 2005 to 2024, 5,033 sessions:

| Forecast | QLIKE, 5 sessions | t against HAR | QLIKE, 21 sessions | t against HAR |
|---|---|---|---|---|
| Random walk (22-day mean) | 0.348 | 6.3 | 0.433 | 3.9 |
| EWMA, 60-day half-life | 0.456 | 5.9 | 0.487 | 2.4 |
| HAR | 0.257 | | 0.334 | |
| HAR with leverage and volume | 0.236 | -4.6 | 0.320 | -2.5 |
| HAR with VIX | 0.215 | -5.6 | 0.324 | -0.8 |

- VIX was above the volatility of the next 21 sessions on 84% of days, by a median 4.3 points.
- VIX helps over 5 sessions, not measurably over 21.
- **Two years are not enough.** From June 2019 to May 2021 the median gap is 6.9 points and the gain of VIX over HAR has
  t = -0.6.
- The Corwin-Schultz spread correction does not suit SPY: its spread of about one cent is far below what daily ranges can
  resolve, so the default is no correction.

The full output is in [results/spy](results/spy).

## Limitations

- **Two indexes.** The study says nothing about agriculture or industrial metals.
- **USO changed.** Until April 2020 it held the front WTI contract, since then several months, so it moves less than the
  front contract. OVX prices options on the fund as it is.
- **Options are priced from one number.** H5 ignores the skew between strikes and the bid-ask spread of real puts.
- **The research sample shaped the rules.** Only the holdout is independent of them.

## Usage

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
pytest -q
impvol data                       # downloads the snapshots into data/ and compares them with results/data.csv
impvol run --sample research      # H1 to H5 on 2007-2018, about a minute; can be rerun at will
impvol run --sample holdout       # 2019 to November 2026: refused once it has been scored
impvol figures
impvol report --ticker SPY --vix-ticker "^VIX"    # one fund against one index; see impvol report --help
```
