# commodity-implied-vol

Options on oil and gold carry the market's own forecast of volatility. What should a commodity portfolio manager use it
for: forecasting risk, setting limits, sizing positions, or deciding when to buy protection?

**Answer: for forecasting risk and for sizing positions.** In one-day limits it beats the usual 60-day volatility, but
over a good GARCH its gain is proven only for long positions in gold. Puts bought at that volatility are no better than
a smaller position: since 2019 they earned back their price in oil only in 2020 and in gold in no year.

OVX (oil) and GVZ (gold) against the usual tools. The rules were fixed on the years 2007 to 2018. The holdout, January
2019 to November 2026, was scored once; it contains the pandemic and the oil shock of 2026.

## Key results

| Use, and what it is compared with | Test | Holdout | Research sample | Holds? |
|---|---|---|---|---|
| **Forecast of variance** against a HAR model: loss lower by | oil, 5 / 21 sessions | 14% / 12% | 14% / 14% | yes / yes, just (p = 0.049) |
| | gold, 5 / 21 sessions | 19% / 14% | 14% / 14% | yes / yes |
| **One-day limits** against a GARCH: tighter by, at the same safety | oil, long / short | 10% / 12% | 4% / 2% | no / no |
| | gold, long / short | 7% / 5% | 13% / 7% | yes / no |
| **Position sizes** against the 60-day rule: volatility of volatility lower by | long-only / trend book | 33% / 28% | 28% / 12% | yes / yes |
| **Protection**: what a 90% put pays minus its price | oil / gold | -0.18 / -0.05 pp | +0.11 / -0.07 pp | no / no |

- **Options are dear on average.** The index stood 24% above the volatility that followed in oil and 15% in gold. In
  gold the gap was gone in 2026.
- **March 2020 shows what the sizes are worth.** Scaled to 10% volatility a year, a long-only book lost 14% in that
  month when sized by the 60-day volatility and 9% when sized by the index. The Sharpe ratio is no argument either way:
  0.94 against 0.86 here, 0.13 against 0.19 in the trend book.
- **Against the 60-day rule the limits win in all four cases,** by 11% to 22% of the limit. The GARCH, which sees only
  past prices and the calendar, gains 6% to 14% on the same rule.
- **OVX reaches Brent and gasoline, not natural gas.** The loss of the 5-session forecast falls by 14% and 11%; in
  natural gas it does not.
- **No verdict depends on the two extreme episodes.** They are the same without March to June 2020 and the months from
  28 February 2026.

![What implied volatility gains in each use](figures/four_uses.png)

*Dots: gain; lines: 90% intervals. A limit counts as proven only if it also wins with an index one day older, after a
correction for four tests.*

![Volatility of a long-only book](figures/book_volatility.png)

## How it was done

- **Data:** OVX and GVZ from FRED; the funds behind them, USO and GLD, and five others from Yahoo Finance.
- **Forecasts:** a log-HAR model with and without the index, re-estimated on past data only.
- **Limits:** the expected shortfall of the worst 2.5% of days, against the market model of
  [egarch-x-skewt](https://github.com/piotr-malysz/egarch-x-skewt), a GARCH with a skewed t and a report calendar.
- **Sizes:** a long-only and a trend book of USO, BNO, UGA and GLD, each position at constant risk, rebalanced weekly.
- **Protection:** a monthly put at 90% of the price against a smaller position with the same expected shortfall.
- **Tests:** Diebold-Mariano with Holm's correction, block bootstrap, Fissler-Ziegel loss, and code that refuses to
  score the holdout twice.

## Reproduce

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
impvol data                       # downloads the snapshots and compares their hashes with results/data.csv
impvol run --sample research      # about a minute
impvol figures
```

`impvol run --sample holdout` is refused: the sample has been scored. The first program of this repository, one fund
against its volatility index, is `impvol report`, by default SPY and VIX.

## More

- [DETAILS.md](DETAILS.md): hypotheses and rules, method, every result, what it means for a portfolio manager,
  limitations, literature
- [results/](results/README.md): all tables; `verdicts.csv` in each sample holds the tests above

## Data and licence

Cboe's index values and Yahoo's prices are downloaded at run time and not redistributed. Code: MIT. Not investment
advice.
