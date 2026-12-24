# commodity-implied-vol: details

The short version is in [README.md](README.md). This file holds the full write-up.

Contents: [Data](#data) · [Hypotheses and decision rules](#hypotheses-and-decision-rules) · [Method](#method) · [Results](#results) · [What this means for a portfolio manager](#what-this-means-for-a-portfolio-manager) · [Limitations](#limitations) · [Related literature](#related-literature) · [SPY and VIX, the reference](#spy-and-vix-the-reference) · [Files](#files) · [Usage](#usage) · [References](#references)

Options carry the market's own forecast of volatility. Cboe turns the options on two funds into indexes: OVX for oil
(USO) and GVZ for gold (GLD). The study asks which decisions of a commodity portfolio manager they improve: the forecast
of risk, the limits of positions, their size, or the choice of protection.

## Data

| Series | What it is | Source |
|---|---|---|
| OVX, GVZ | volatility of the next 30 calendar days implied by options on USO and GLD; from 10 May 2007 and 3 June 2008 | Cboe, through FRED |
| USO, GLD | the funds behind the two indexes: WTI futures and gold bullion | Yahoo Finance |
| BNO, UGA, UNG, SLV | Brent, gasoline, natural gas, silver: do OVX and GVZ reach further than their own fund? | Yahoo Finance |
| SPY, VIX | a reference with a known answer | Yahoo Finance, FRED |

- **Funds instead of futures.** The indexes price options on the funds, and both close at about the same time, while
  futures settle hours earlier. The funds are free and anyone can download the same numbers. The roll-adjusted futures
  of [egarch-x-skewt](https://github.com/piotr-malysz/egarch-x-skewt) and
  [commodity-vol-targeting](https://github.com/piotr-malysz/commodity-vol-targeting) are not used: on 5 December 2026
  their author [took the file out](https://github.com/ArturSepp/TrendFollowingSystems/blob/main/CHANGELOG.md) of his
  repository and now asks users for their own licensed copy.
- **Snapshots.** Prices are adjusted for splits and dividends. Every file is stored on the first download and its
  SHA-256 is in [results/data.csv](results/data.csv). Nothing is redistributed: the index values are Cboe's. A second
  download gives the same files except SPY, whose adjusted prices differ in the sixth decimal; all tables but the rows
  of SPY then come out identical.
- **Checks.** From 2019 all seven funds have the same 1,989 sessions, no duplicates, no empty bars, and a value of the
  index on every one of them. In BNO 27 early sessions without trading are dropped.

## Hypotheses and decision rules

Written down on the research sample and committed before the holdout was read (commit `39f003b`). The research sample
ends on 31 December 2018. The holdout runs from January 2019 to November 2026 and was scored once: the code refuses a
second run and [results/.scored_holdout](results/.scored_holdout) records the commit and the time. It was read once more
to recompute H1, H2, H4, H5 and the limits from the index with a second, separately written program, which gave the same
numbers. A window of several sessions belongs to a sample only if all of it does.

| | Hypothesis | It holds if | Power |
|---|---|---|---|
| H1 | Options are dear: mean ln(realized / implied variance) over the next 21 sessions is below zero | the 90% block bootstrap interval is below zero | near 100% |
| H2 | The index improves a HAR forecast of variance over the next 5 and 21 sessions | QLIKE is lower, one-sided Diebold-Mariano test at 5% after Holm over the four tests | oil 100% and 95%, gold 100% and 58% |
| H3 | A one-day limit set from the index beats the GARCH of egarch-x-skewt | the joint loss of VaR and expected shortfall is lower, same test, four tests; and also with the index one day older | oil long 73%, short 29%; gold long 81%, short 95% |
| H4 | Positions sized by the index keep a book closer to its risk target than the 60-day rule | the 90% interval of the change in volatility of volatility is below zero | long-only 100%, trend 81% |
| H5 | A put is better than a smaller position with the same expected shortfall | the 90% interval of the put's payout minus its price is above zero | oil 9%, gold 0% |

Power is the chance to pass if the effect is as large as in the research sample, before Holm, so it is an upper bound.
H5 is not expected to hold; the question is how much a put costs. As a control, OVX should not improve the forecast of
natural gas.

A use is recommended only if its tests hold on the holdout; where the second version below disagrees, the answer says
so.

Four points were settled in advance:

1. **Extreme episodes.** The holdout contains the pandemic and the oil supply shock that began with the hostilities in
   the Middle East on 28 February 2026, described in notes by Federal Reserve staff as the largest in history
   ([3 September 2026](https://www.federalreserve.gov/econres/notes/feds-notes/revisiting-the-forecasting-potential-of-futures-prices-20260903.html),
   [9 October 2026](https://www.federalreserve.gov/econres/notes/feds-notes/convenience-yields-risk-premiums-and-the-interpretation-of-oil-futures-prices-during-geo-conflict-20261009.html)).
   The main result includes both. A second version leaves out March to June 2020 and everything from 28 February 2026.
2. **Thirty days against one.** The indexes look a month ahead, a limit one day. The scale and the tail that turn one
   into the other come from past data only.
3. **Closing times.** The index can close a few minutes after the fund, so H3 must also hold with an index one day
   older.
4. **What was known before.** A preprint reports gold forecasts with GVZ for 2021 to 2026: a higher out-of-sample R²,
   not significantly ([Hysa 2026](https://doi.org/10.2139/ssrn.6978741), not read in full). The holdout is therefore not
   completely blind for gold.

## Method

**Forecasts.** The target is the mean daily variance, Garman-Klass plus the overnight gap, over the next 5 or 21
sessions. HAR regresses its log on the variance of the last day, week and month; "HAR + implied" adds the log of the
variance that the index implies, so the regression itself takes out the premium. Both are re-estimated every 21 sessions
on all past days that have an index, at least 500. Newey-West lags equal the horizon. The value in basis points is the
yearly utility of an investor who holds risk constant (Bollerslev, Hood, Huss and Pedersen 2018).

**Limits.** The limit of a position is the expected shortfall of its worst 2.5% of days, for the next session, long and
short apart:

| Limit | Volatility | Multiple |
|---|---|---|
| 60-day rule | EWMA with a half-life of 60 sessions | normal |
| Market model | the robust EGARCH of egarch-x-skewt with its calendar of weekends and EIA reports | Hansen's skewed t, skewness follows the 12-month trend |
| Implied | yesterday's index as a daily volatility | average of the market's own past worst 2.5% of days, in units of the index |
| Market model + implied | both, weighted by their past fit | as for implied |

Everything is set each January on past data. Limits are compared by the loss of Fissler and Ziegel (2016). For a limit
that keeps its promise the mean loss is the mean log of the expected shortfall, so a change d is worth as much as a
limit changed by exp(d) - 1 at the same safety: 3% tighter for d = -0.03, 22% for d = -0.25. The market model is taken
over from egarch-x-skewt; its limits for USO and GLD to 2018 agree with the original within 0.3%.

**Position sizes.** Two books of USO, BNO, UGA and GLD, the funds whose forecasts the index improves in the research
sample: long-only, and trend (the sign of the past year's return). Each position is 40% / volatility / number of funds,
set on the last session of the week, 5 bp per unit traded. The index is scaled by the ratio of realized to implied
variance in the past. Volatility of volatility is the standard deviation of the log of the book's volatility over blocks
of 21 sessions. Even a perfect forecast leaves about 0.15, the noise of measuring volatility from 21 days.

**Protection.** Every session a holder of the fund either buys a put struck at 90% of the price for the next 21 sessions
or holds the smaller position that has the same expected shortfall (worst 5% of outcomes). The drift of the sample is
taken out; without it the smaller position costs nothing, so the put has to pay out more than its price. The price is
Black-76 at the index, one volatility for every strike and no trading cost. Real puts this far below the price are
dearer, so the test leans towards the put.

## Results

| | Test | Research sample | Holdout | Without the episodes | Holds? |
|---|---|---|---|---|---|
| H1 | oil, mean ln(realized / implied variance) | -0.35 (-0.42 to -0.28) | -0.44 (-0.54 to -0.34) | -0.47 (-0.55 to -0.39) | **yes** |
| | gold | -0.42 (-0.49 to -0.35) | -0.28 (-0.36 to -0.19) | -0.29 (-0.38 to -0.20) | **yes** |
| H2 | oil, 5 sessions, change in loss | -14%, p < 0.001 | -14%, p < 0.001 | -13%, p < 0.001 | **yes** |
| | oil, 21 sessions | -14%, p < 0.001 | -12%, p = 0.049 | -20%, p = 0.006 | **yes**, just |
| | gold, 5 sessions | -14%, p < 0.001 | -19%, p < 0.001 | -21%, p < 0.001 | **yes** |
| | gold, 21 sessions | -14%, p = 0.026 | -14%, p = 0.002 | -21%, p < 0.001 | **yes** |
| H3 | oil long, loss minus the market model's | -0.040, p = 0.042 | -0.100, p = 0.104 | -0.063, p = 0.216 | no |
| | oil short | -0.016, p = 0.375 | -0.132, p = 0.104 | -0.083, p = 0.216 | no |
| | gold long | -0.139, p = 0.017 | -0.074, p = 0.015 | -0.074, p = 0.021 | **yes** |
| | gold short | -0.076, p = 0.003 | -0.047, p = 0.104 | -0.030, p = 0.216 | no |
| H4 | long-only book, change in volatility of volatility | -0.073 (-0.099 to -0.046) | -0.117 (-0.154 to -0.076) | -0.096 (-0.121 to -0.066) | **yes** |
| | trend book | -0.047 (-0.076 to -0.017) | -0.110 (-0.150 to -0.068) | -0.082 (-0.108 to -0.050) | **yes** |
| H5 | oil, put minus smaller position, pp | +0.11 (-0.31 to +0.62) | -0.18 (-0.95 to +0.96) | -0.67 (-0.87 to -0.46) | no |
| | gold | -0.07 (-0.14 to 0.00) | -0.05 (-0.08 to -0.03) | -0.04 (-0.06 to -0.03) | no |

In brackets 90% intervals; p-values are one-sided, after Holm, and for H3 the larger of the two ages of the index. The
control holds: OVX does not improve the forecast of natural gas (holdout t = 0.7 and 1.5, on the wrong side).

![What implied volatility gains in each use](figures/four_uses.png)

### The premium

| | Oil: research | Oil: holdout | Gold: research | Gold: holdout |
|---|---|---|---|---|
| Days with the index above the volatility that followed | 78% | 79% | 83% | 73% |
| Index over that volatility, geometric mean | 19% | 24% | 23% | 15% |
| Gap, median, points | 5.3 | 9.1 | 3.4 | 2.3 |

For SPY and VIX the geometric mean is 33% in both samples. In gold the premium melted at the end: ln(realized / implied
variance) was -0.17 in 2024, -0.10 in 2025 and 0.00 in 2026. It does not predict prices: a regression of the fund's next
21 sessions on the premium has an R² of at most 1.3% and no slope with |t| above 1.6.

![Index and the volatility that followed](figures/premium.png)

### Forecasts

Change in QLIKE when the index joins HAR, with the Diebold-Mariano t:

| Fund, index | Research: 5 sessions | 21 sessions | Holdout: 5 sessions | 21 sessions |
|---|---|---|---|---|
| Oil, OVX | -14% (-5.4) | -14% (-3.4) | -14% (-3.9) | -12% (-1.7) |
| Gold, GVZ | -14% (-4.5) | -14% (-1.9) | -19% (-5.0) | -14% (-3.1) |
| Brent, OVX | -16% (-5.9) | -11% (-3.5) | -14% (-4.2) | -10% (-1.7) |
| Gasoline, OVX | -9% (-3.7) | -12% (-3.1) | -11% (-2.9) | -6% (-1.0) |
| Silver, GVZ | -6% (-2.7) | -7% (-1.4) | -4% (-0.9) | +2% (0.3) |
| Natural gas, OVX (control) | 0% (-0.2) | -1% (-0.1) | +1% (0.7) | +5% (1.5) |
| S&P 500, VIX (reference) | -15% (-4.6) | -3% (-0.8) | -16% (-3.8) | -3% (-0.5) |

- **The gain is steady.** On the holdout the index improves the 5-session forecast of oil in seven of eight years and of
  gold in all eight; over 21 sessions it is seven of eight in both.
- **What it is worth.** To an investor who holds risk constant, HAR with the index was worth 53 basis points a year more
  than the 60-day volatility in oil (90% interval 18 to 97) and 24 in gold (10 to 41), over 5 sessions. Most of this
  comes from HAR; the index itself adds 10 in each (5 to 16 and 6 to 14).

### Limits

Holdout, 1,989 days. A limit promises that 2.5% of days go beyond it and that the loss on them equals the limit on
average.

| Position | Days beyond the limit: rule / GARCH / index | Loss on them over the promised one: rule / GARCH / index | Loss function against the rule: GARCH / index | Index against GARCH | ... with the index one day older |
|---|---|---|---|---|---|
| Oil, long | 3.1% / 2.7% / 1.8% | 1.28 / 1.16 / 1.03 | -0.147 / -0.247 | -0.100 (-2.7) | -0.054 (-1.5) |
| Oil, short | 2.3% / 3.0% / 2.1% | 1.14 / 1.09 / 1.01 | -0.078 / -0.210 | -0.132 (-1.9) | -0.116 (-1.7) |
| Gold, long | 3.2% / 2.7% / 3.0% | 1.17 / 0.98 / 1.01 | -0.067 / -0.141 | -0.074 (-3.2) | -0.060 (-2.7) |
| Gold, short | 3.2% / 3.2% / 3.0% | 1.10 / 0.95 / 0.97 | -0.073 / -0.120 | -0.047 (-1.9) | -0.050 (-1.8) |

In brackets Diebold-Mariano t.

- **The index is better than the 60-day rule everywhere** (t from -2.6 to -3.8, about the same with the older index).
  This comparison was background, not a hypothesis.
- **Against the GARCH the gain has the right sign in all four cases,** larger than in the research sample for oil and
  smaller for gold, but only long positions in gold pass the full rule. For oil long the same-day index alone would
  pass; a part of its lead may come from closing a few minutes later.
- **The index is too careful in oil.** Its long limit fails on 1.8% of days instead of 2.5%, partly because the premium
  has grown since the multiple was learned.
- **Both together are no better than the index alone.**
- **Its reach is short.** With OVX the limits of Brent and gasoline beat the rule (t from -2.1 to -3.7) but the GARCH
  clearly only for long Brent (t = -2.8). With GVZ silver gains nothing certain, and with OVX natural gas is far worse
  than under either rival.

### Position sizes

Research sample / holdout in every cell:

| Book | Sized by | Volatility of volatility | Worst month at 10% volatility | Sharpe ratio | Traded, times a year |
|---|---|---|---|---|---|
| Long-only | 60-day rule | 0.26 / 0.35 | -8.1% / -13.9% | -0.25 / 0.86 | 1.8 / 1.6 |
| | index | 0.19 / 0.23 | -7.3% / -9.1% | -0.21 / 0.94 | 7.4 / 6.8 |
| | HAR | 0.21 / 0.25 | -7.4% / -9.6% | -0.24 / 0.90 | 8.1 / 8.7 |
| | HAR + index | 0.19 / 0.23 | -7.4% / -8.8% | -0.21 / 0.92 | 7.7 / 7.2 |
| Trend | 60-day rule | 0.40 / 0.39 | -6.2% / -6.1% | 0.49 / 0.19 | 15.0 / 14.4 |
| | index | 0.35 / 0.28 | -6.2% / -6.1% | 0.50 / 0.13 | 21.1 / 19.1 |
| | HAR | 0.37 / 0.31 | -5.9% / -6.4% | 0.40 / 0.05 | 21.7 / 21.9 |
| | HAR + index | 0.35 / 0.29 | -6.1% / -6.2% | 0.47 / 0.10 | 22.1 / 20.3 |

- **Risk stays closer to its target.** Even a perfect forecast would leave about 0.15, so of the 0.20 that can be taken
  away in the long-only book the index takes 0.12.
- **The index is early in a crisis.** From 19 February 2020 to Friday 6 March, the last rebalancing before the crash,
  the 60-day volatility of USO rose from 29% to 36% and OVX from 32% to 65%. In March the long-only book lost 41% when
  sized by the first and 27% when sized by the second; scaled to 10% volatility a year, 13.9% and 9.1%.
- **The Sharpe ratio is no argument.** It rises a little in the long-only book and falls a little in the trend book.

![Volatility of a long-only book](figures/book_volatility.png)

### Protection

A put for the next 21 sessions, in % of the fund's price:

| Fund and put | Research: price / payout / difference | Holdout: price / payout / difference | Position with the same shortfall |
|---|---|---|---|
| Oil, 90% | 0.95 / 1.06 / +0.11 (-0.31 to +0.62) | 1.50 / 1.33 / -0.18 (-0.95 to +0.96) | 47% |
| Oil, 90%, volatility 10% higher | 1.20 / 1.06 / -0.14 (-0.55 to +0.36) | 1.84 / 1.33 / -0.52 (-1.28 to +0.59) | 49% |
| Oil, one deviation below | 0.82 / 0.87 / +0.05 (-0.29 to +0.44) | 0.97 / 0.92 / -0.06 (-0.65 to +0.84) | 65% |
| Gold, 90% | 0.15 / 0.09 / -0.07 (-0.14 to 0.00) | 0.09 / 0.04 / -0.05 (-0.08 to -0.03) | 95% |
| Gold, 90%, volatility 10% higher | 0.21 / 0.09 / -0.13 (-0.21 to -0.05) | 0.13 / 0.04 / -0.10 (-0.13 to -0.06) | 96% |
| Gold, one deviation below | 0.46 / 0.31 / -0.15 (-0.27 to -0.01) | 0.43 / 0.23 / -0.20 (-0.28 to -0.11) | 81% |

- **In oil the result rests on one spring.** Puts bought in 2020 earned 3.8 points more than they cost; those of every
  other year of the holdout lost, 0.2 to 1.4 points for each 21 sessions. Without the episodes the loss is clear: -0.67
  (-0.87 to -0.46). Over both samples they paid in five of twenty years: 2008, 2014, 2015, 2018 and 2020.
- **In gold puts lost in all eight years,** and in the research sample in every year but 2013.
- **When not to buy.** Exploratory: in both funds and both samples the put did worst when the index stood high against
  the HAR forecast, on the holdout -0.48 in oil and -0.09 in gold. In oil this rests on 2020: without the episodes a low
  index was no better.

## What this means for a portfolio manager

1. **Put OVX and GVZ into the volatility forecast,** but not at face value: on average they are 24% and 15% too high. A
   regression on past volatility and the index corrects this by itself.
2. **Size positions by the scaled index if the book has to hold a risk target.** It reacts on the day of the news.
   Expect steadier risk and four times the trading in a long-only book, not a higher Sharpe ratio. For trend books
   [commodity-vol-targeting](https://github.com/piotr-malysz/commodity-vol-targeting) found that fast volatility
   forecasts lower it; here too it is no better.
3. **Replace the 60-day rule in daily limits.** Yesterday's index times a multiple learned from the past is enough and
   needs no model. For a desk that already runs a GARCH with a report calendar the gain is proven only for long gold.
4. **Hold a smaller position instead of buying puts as a habit.** Half the oil position has the same expected shortfall
   as the full one with a put, and no premium to pay. A put makes sense for a view on a crash, not as a standing hedge.
5. **Forecast Brent and gasoline with OVX too,** but not natural gas, and do not count on GVZ for silver.

## Limitations

- **Two indexes.** The study says nothing about agriculture or industrial metals.
- **One holdout.** It holds one pandemic and one war. It is used up: anything tried on these years from now on is
  exploratory.
- **The research sample shaped the rules,** and for gold a preprint had already used part of the holdout. Only a new
  sample would be fully independent.
- **H3 is close to undecided in oil.** With the effect of the research sample the test had a power of 73% for long and
  29% for short positions, so "not proven" does not mean "no gain".
- **Funds, not futures.** USO held the front WTI contract until April 2020 and several months since then, so it moves
  less than the front contract. A manager of futures gets the index hours after the settlement.
- **Options are priced from one number.** H5 ignores the skew between strikes and the bid-ask spread of real puts. Both
  make puts dearer.
- **Trading costs are 5 basis points for every fund.** Gasoline and Brent funds are thinner than that suggests.

## Related literature

- **The premium.** Trolle and Schwartz (2010) measure a mean log ratio of realized to implied variance of -0.265 for oil
  in 1996 to 2006; Prokopczuk, Symeonidis and Wese Simen (2017, not read in full) find negative premia in most commodity
  markets. H1 adds the years to 2026.
- **Forecasts: a contested question.** Haugom et al. (2014) find OVX the strongest predictor of daily oil volatility,
  with no significant gain at the monthly horizon, and Gong and Lin (2018, not read in full) find gains out of sample.
  Haukvik, Cheraghali and Molnár (2024, not read in full) find a gain in sample and none out of sample. H2 sides with
  the first two: a clear gain over 5 sessions, a narrow one over 21. For gold Hysa (2026, not read in full) reports
  gains for 2021 to 2026 that are not significant. Gilder and Tsiaras (2020) rank OVX last among option-implied measures
  of oil volatility, so a better measure could do more.
- **Limits.** For WTI in 2015 to 2019 implied volatility is a strong predictor of expected shortfall (Axcrona et al.
  2026, not read in full), and for oil, gold and silver it takes over most of what realized volatility says about the
  tails, in sample (Čech and Baruník 2019). Against it: OVX did not improve value at risk through the pandemic (Echaust
  and Just 2021), and for equity indexes implied volatility loses to a GJR-GARCH (Bams, Blanchard and Lehnert 2017, not
  read in full). H3 lands in between. In Kuang (2022) a GARCH with leverage and a skewed t is usually best for oil,
  which is why the rival here is one.
- **Position sizes.** Harvey et al. (2018) find that volatility targeting makes risk steadier and tail losses smaller in
  almost every market, while the Sharpe ratio of commodities stays about the same; Kang and Kwon (2021) see no
  significant improvement of commodity portfolios out of sample. H4 agrees with both.
- **Protection.** For the S&P 500 Israelov (2018, not read in full) shows that a smaller position limits drawdowns
  better than puts once options carry a premium.

## SPY and VIX, the reference

The repository started as a comparison of VIX with the volatility of SPY, and that program is still here as `impvol
report`. It estimates daily variance from open, high, low and close (Parkinson, Garman-Klass, Rogers-Satchell,
Garman-Klass plus the overnight gap, Yang-Zhang, with an optional correction for the bid-ask spread), compares it with
the index and tests forecasts out of sample. For SPY from 2005 to 2024, 5,033 sessions:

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
- The Corwin-Schultz spread correction does not suit SPY: its spread of about one cent is far below what daily ranges
  can resolve, so the default is no correction.

The full output is in [results/spy](results/spy).

## Files

| File in `src/impvol/` | Holds |
|---|---|
| `config.py` | every fixed choice: markets, samples, horizons, test levels |
| `data.py` | snapshots from Yahoo Finance and FRED; the cut at the end of a sample |
| `guard.py` | the holdout is scored once, and nothing reads it before |
| `estimators.py`, `spread.py` | daily variance from open, high, low and close; the bid-ask correction |
| `forecast.py` | HAR with and without the index, QLIKE, utility (H2) |
| `premium.py` | implied against realized variance (H1); exploratory test on returns |
| `garch.py` | the market model of egarch-x-skewt |
| `limits.py` | one-day limits (H3) |
| `sizing.py` | the two books (H4) |
| `protection.py` | puts against a smaller position (H5) |
| `stats.py` | Diebold-Mariano, Holm, block bootstrap, Fissler-Ziegel loss, Kupiec |
| `study.py` | one sample from data to verdicts |
| `figures.py`, `report.py`, `cli.py` | figures, the one-ticker report, the `impvol` command |

74 tests run on simulated data: no limit, forecast or position may see its own day, the decision rules are checked on
made-up tables, and a small copy of the whole study is run from start to finish.

## Usage

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
pytest -q
impvol data                       # downloads the snapshots into data/ and compares them with results/data.csv
impvol run --sample research      # H1 to H5 on 2007-2018, about a minute; can be rerun at will
impvol figures
impvol report --ticker SPY --vix-ticker "^VIX"    # one fund against one index; see impvol report --help
```

`impvol run --sample holdout` stops with a message. `--force` overrides it, and the rerun is recorded in
`results/.scored_holdout`.

## References

- Axcrona A. H. E., Borge S. R., Gagnon M.-H., Power G., Risstad M., Semlitsch L., Westgaard S. (2026), [Forecasting WTI
  expected shortfall: the role of option-implied higher-order moments and the futures curve
  slope](https://doi.org/10.1080/14697688.2026.2724005), Quantitative Finance 26(10), 1665-1698.
- Bams D., Blanchard G., Lehnert T. (2017), [Volatility measures and
  Value-at-Risk](https://doi.org/10.1016/j.ijforecast.2017.04.004), International Journal of Forecasting 33(4), 848-863.
- Black F. (1976), [The pricing of commodity contracts](https://doi.org/10.1016/0304-405X%2876%2990024-6), Journal of
  Financial Economics 3(1-2), 167-179.
- Bollerslev T., Hood B., Huss J., Pedersen L. H. (2018), [Risk everywhere: modeling and managing
  volatility](https://doi.org/10.1093/rfs/hhy041), Review of Financial Studies 31(7), 2729-2773.
- Čech F., Baruník J. (2019), [Panel quantile regressions for estimating and predicting the value-at-risk of
  commodities](https://doi.org/10.1002/fut.22017), Journal of Futures Markets 39(9), 1167-1189.
- Corsi F. (2009), [A simple approximate long-memory model of realized
  volatility](https://doi.org/10.1093/jjfinec/nbp001), Journal of Financial Econometrics 7(2), 174-196.
- Diebold F. X., Mariano R. S. (1995), [Comparing predictive accuracy](https://doi.org/10.1080/07350015.1995.10524599),
  Journal of Business and Economic Statistics 13(3), 253-263.
- Echaust K., Just M. (2021), [Tail dependence between Crude Oil Volatility Index and WTI oil price movements during the
  COVID-19 pandemic](https://doi.org/10.3390/en14144147), Energies 14(14), 4147.
- Fissler T., Ziegel J. F. (2016), [Higher order elicitability and Osband's
  principle](https://doi.org/10.1214/16-AOS1439), Annals of Statistics 44(4), 1680-1707.
- Garman M. B., Klass M. J. (1980), [On the estimation of security price volatilities from historical
  data](https://doi.org/10.1086/296072), Journal of Business 53(1), 67-78.
- Gilder D., Tsiaras L. (2020), [Volatility forecasts embedded in the prices of crude-oil
  options](https://doi.org/10.1002/fut.22114), Journal of Futures Markets 40(7), 1127-1159.
- Gong X., Lin B. (2018), [The incremental information content of investor fear gauge for volatility forecasting in the
  crude oil futures market](https://doi.org/10.1016/j.eneco.2018.06.005), Energy Economics 74, 370-386.
- Hansen B. E. (1994), [Autoregressive conditional density estimation](https://doi.org/10.2307/2527081), International
  Economic Review 35(3), 705-730.
- Harvey C. R., Hoyle E., Korgaonkar R., Rattray S., Sargaison M., Van Hemert O. (2018), [The impact of volatility
  targeting](https://doi.org/10.3905/jpm.2018.45.1.014), Journal of Portfolio Management 45(1), 14-33.
- Haugom E., Langeland H., Molnár P., Westgaard S. (2014), [Forecasting volatility of the U.S. oil
  market](https://doi.org/10.1016/j.jbankfin.2014.05.026), Journal of Banking and Finance 47, 1-14.
- Haukvik N., Cheraghali H., Molnár P. (2024), [The role of investors' fear in crude oil volatility
  forecasting](https://doi.org/10.1016/j.ribaf.2024.102353), Research in International Business and Finance 70, 102353.
- Holm S. (1979), A simple sequentially rejective multiple test procedure, Scandinavian Journal of Statistics 6(2),
  65-70.
- Hysa E. (2026), [Volatility forecasting in gold futures: HAR models, options-implied volatility, and the limits of
  directional inference](https://doi.org/10.2139/ssrn.6978741), SSRN preprint.
- Israelov R. (2018), [Pathetic protection: the elusive benefits of protective
  puts](https://doi.org/10.3905/jai.2018.1.066), Journal of Alternative Investments 21(3), 6-33.
- Kang J., Kwon K. Y. (2021), [Volatility-managed commodity futures portfolios](https://doi.org/10.1002/fut.22175),
  Journal of Futures Markets 41(2), 159-178.
- Kuang W. (2022), [Oil tail-risk forecasts: from financial crisis to
  COVID-19](https://doi.org/10.1057/s41283-022-00100-2), Risk Management 24(4), 420-460.
- Kupiec P. H. (1995), [Techniques for verifying the accuracy of risk measurement
  models](https://doi.org/10.3905/jod.1995.407942), Journal of Derivatives 3(2), 73-84.
- Patton A. J. (2011), [Volatility forecast comparison using imperfect volatility
  proxies](https://doi.org/10.1016/j.jeconom.2010.03.034), Journal of Econometrics 160(1), 246-256.
- Patton A. J., Ziegel J. F., Chen R. (2019), [Dynamic semiparametric models for expected shortfall (and
  Value-at-Risk)](https://doi.org/10.1016/j.jeconom.2018.10.008), Journal of Econometrics 211(2), 388-413.
- Prokopczuk M., Symeonidis L., Wese Simen C. (2017), [Variance risk in commodity
  markets](https://doi.org/10.1016/j.jbankfin.2017.05.003), Journal of Banking and Finance 81, 136-149.
- Trolle A. B., Schwartz E. S. (2010), [Variance risk premia in energy
  commodities](https://doi.org/10.3905/jod.2010.17.3.015), Journal of Derivatives 17(3), 15-32.
