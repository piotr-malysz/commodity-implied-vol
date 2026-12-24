# commodity-implied-vol

Options on oil and gold carry the market's own forecast of volatility. What should a commodity portfolio manager use it
for: forecasting risk, setting limits, sizing positions, or deciding when to buy protection?

**The holdout, January 2019 to November 2026, has not been scored yet.** Hypotheses, decision rules and the results on the
research sample are in [DETAILS.md](DETAILS.md).

```bash
pip install -r requirements-lock.txt && pip install -e . --no-deps
impvol data
impvol run --sample research
```
