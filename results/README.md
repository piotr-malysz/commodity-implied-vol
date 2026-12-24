# Results

Written by `impvol run`; read with [DETAILS.md](../DETAILS.md).

| Folder or file | Contents |
|---|---|
| `research/` | May 2007 to December 2018, can be rerun |
| `holdout/` | January 2019 to November 2026, scored once on 24 December 2026 |
| `.scored_holdout` | the commit and the time of that run, and of a second reading that checked the numbers |
| `data.csv` | every snapshot: source, first and last day, rows, SHA-256 |
| `spy/` | output of `impvol report` for SPY and VIX, 2005 to 2024 |

## In each sample folder

| File | Contents |
|---|---|
| `verdicts.csv` | H1 to H5: estimate, interval or p-value, Holm's correction, and whether the hypothesis holds |
| `premium.csv` | H1: the index against the volatility of the next 21 sessions |
| `forecasts.csv` | H2: QLIKE of every model, market and horizon; `against_har` is the change in loss, `bp_over_*` the yearly utility in basis points |
| `limits.csv` | H3: breaches, loss over the promised one, Fissler-Ziegel loss; `loss_minus_model` and `loss_minus_rule` compare with the GARCH and the 60-day rule |
| `sizing.csv` | H4: volatility, Sharpe ratio, volatility of volatility, worst month and trading of both books |
| `protection.csv` | H5: price and payout of the put in % of the fund's price, and the position with the same expected shortfall |
| `protection_by_price.csv` | the same put when the index is low, middling or high against the HAR forecast; exploratory |
| `returns_exploratory.csv` | does the premium predict the fund's return over the next 21 sessions? |
| `by_year.csv` | the estimates of H1, H2, H3 and H5 in every calendar year, by day of forecast |
| `cuts.json`, `power.csv` | research only: the terciles used in `protection_by_price.csv`, and the power of each test on the holdout |

`version` is `all`, or `without episodes`: the holdout without March to June 2020 and without the months from 28
February 2026; the research sample has no episodes. In `limits.csv`, `index_age` tells whether the limit used the index
of the previous close or one a day older. Markets are named by their funds: USO oil, GLD gold, BNO Brent, UGA gasoline,
UNG natural gas, SLV silver, SPY the S&P 500.
