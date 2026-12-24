"""One sample from data to verdicts: the tables of H1 to H5 and whether each hypothesis holds.

Hypotheses and rules are in DETAILS.md. They were fixed on the research sample, before the holdout was read.
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import forecast, guard, limits, premium, protection, sizing
from .config import (
    CONTROL,
    DATA,
    HOLDOUT_SESSIONS,
    HORIZONS,
    LEVEL,
    MAIN,
    MARKETS,
    MONTH,
    REFERENCE,
    RESULTS,
    SAMPLES,
    Config,
    Sample,
)
from .data import load_market
from .estimators import build_results
from .stats import holm, windows

log = logging.getLogger(__name__)


def compute(name: str, cuts: dict | None = None, cache_dir: Path = DATA) -> dict[str, pd.DataFrame]:
    """Every table of one sample. Data after the sample's last day are cut off before anything is calculated."""
    sample = SAMPLES[name]
    results = {t: build_results(load_market(t, sample.end, cache_dir), Config()) for t in MARKETS}
    log.info("variance forecasts")
    forecasts = forecast.study(results)
    log.info("limits")
    models = {t: limits.market_model(results[t], m.petroleum) for t, m in MARKETS.items() if t not in REFERENCE}
    same_day = {t: limits.forecasts(results[t], models[t]) for t in models}
    day_older = {t: limits.forecasts(results[t], models[t], extra_lag=1) for t in MAIN}
    log.info("books and puts")
    traded = sizing.books(results, forecasts)
    main = {t: results[t] for t in MAIN}
    own_index = main | {t: results[t] for t in REFERENCE}
    tables: dict[str, list[pd.DataFrame]] = {}
    for version, episodes in (("all", True), ("without episodes", False)):
        if not episodes and not sample.episodes:
            continue
        thirds, used = protection.by_price(main, forecasts, sample, cuts, episodes)
        parts = {
            "premium": premium.table(own_index, sample, episodes),
            "forecasts": forecast.table(forecasts, sample, episodes),
            "limits": pd.concat([limits.table(results, same_day, sample, episodes).assign(index_age="same day"),
                                 limits.table(results, day_older, sample, episodes).assign(index_age="one day older")]),
            "sizing": sizing.table(traded, sample, episodes),
            "protection": protection.table(main, sample, episodes),
            "protection_by_price": thirds,
            "returns_exploratory": premium.returns(main, forecasts, sample, episodes),
        }
        for key, t in parts.items():
            tables.setdefault(key, []).append(t.assign(version=version))
        if episodes:
            kept = used
    out = {k: pd.concat(v, ignore_index=True) for k, v in tables.items()}
    out["verdicts"] = verdicts(out)
    out["by_year"] = by_year(main, forecasts, same_day, sample)
    out["cuts"] = kept
    return out


def by_year(main: dict, forecasts: dict, limit_sets: dict, sample: Sample) -> pd.DataFrame:
    """Descriptive: the estimate behind H1, H2, H3 and H5 in every calendar year of the sample."""
    parts = []

    def add(hypothesis, test, daily: pd.DataFrame, estimate):
        g = daily.groupby(daily.index.year)
        table = {"hypothesis": hypothesis, "test": test, "days": g.size(), "estimate": g.apply(estimate)}
        parts.append(pd.DataFrame(table))

    for t, res in main.items():
        name = MAIN[t].name
        ratio = premium.log_ratio(res)[windows(res.index, MONTH, sample)].dropna()
        add("H1", name, ratio.to_frame("x"), lambda d: d["x"].mean())
        for h in HORIZONS:
            f = forecasts[t, h]
            f = f[windows(f.index, h, sample)].dropna()
            loss = pd.DataFrame({m: forecast.qlike_series(f["realized"], f[m]) for m in ("HAR", "HAR + implied")})
            add("H2", f"{name}, {h} sessions", loss, lambda d: d["HAR + implied"].mean() / d["HAR"].mean() - 1)
        for side, d in limits.losses(res, limit_sets[t], sample).items():
            gap = d[limits.IMPLIED, "loss"] - d[limits.MODEL, "loss"]
            add("H3", f"{name}, {side}", gap.to_frame("x"), lambda d: d["x"].mean())
        o = protection.outcomes(res, sample)
        add("H5", name, (100 * (o["payoff"] - o["price"])).to_frame("x"), lambda d: d["x"].mean())
    return pd.concat(parts).rename_axis("year").reset_index()[["hypothesis", "test", "year", "days", "estimate"]]


def verdicts(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The decision rules of H1 to H5, one row per test."""
    rows = []

    def add(hypothesis, test, version, estimate, unit, lo=None, hi=None, p=None, p_holm=None, holds=False):
        rows.append({"hypothesis": hypothesis, "test": test, "version": version, "estimate": estimate, "unit": unit,
                     "lo90": lo, "hi90": hi, "p_one_sided": p, "p_holm": p_holm, "holds": bool(holds)})

    for version in tables["premium"]["version"].unique():
        t = {k: v[v["version"] == version] for k, v in tables.items()}
        h1 = t["premium"].set_index("market")
        for m in MAIN:
            r = h1.loc[m]
            add("H1", MAIN[m].name, version, r["log_ratio"], "ln realized / implied variance", r["lo90"], r["hi90"],
                holds=r["hi90"] < 0)
        h2 = t["forecasts"][t["forecasts"]["model"] == "HAR + implied"].set_index(["market", "horizon"])
        tests = [(m, h) for m in MAIN for h in HORIZONS]
        adjusted = holm(h2.loc[tests, "p_one_sided"])
        for (m, h), q in zip(tests, adjusted, strict=True):
            r = h2.loc[(m, h)]
            add("H2", f"{MAIN[m].name}, {h} sessions", version, r["against_har"], "change in QLIKE against HAR",
                p=r["p_one_sided"], p_holm=q, holds=q < LEVEL)
        for h in HORIZONS:
            r = h2.loc[(CONTROL, h)]
            add("H2 control", f"{MARKETS[CONTROL].name}, {h} sessions", version, r["against_har"],
                "change in QLIKE against HAR", p=r["p_one_sided"], holds=r["p_one_sided"] >= LEVEL)
        h3 = t["limits"][t["limits"]["model"] == limits.IMPLIED].set_index(["index_age", "market", "side"])
        tests = [(m, s) for m in MAIN for s in limits.SIDES]
        fresh = holm([h3.loc[("same day", m, s), "p_model"] for m, s in tests])
        older = holm([h3.loc[("one day older", m, s), "p_model"] for m, s in tests])
        for (m, s), q, q_old in zip(tests, fresh, older, strict=True):
            r = h3.loc[("same day", m, s)]
            add("H3", f"{MAIN[m].name}, {s}", version, r["loss_minus_model"], "loss minus the market model's",
                p=r["p_model"], p_holm=max(q, q_old), holds=max(q, q_old) < LEVEL)
        h4 = t["sizing"][t["sizing"]["model"] == sizing.IMPLIED].set_index("book")
        for book, r in h4.iterrows():
            add("H4", f"{book} book", version, r["change"], "change in volatility of volatility", r["lo90"], r["hi90"],
                holds=r["hi90"] < 0)
        h5 = t["protection"][t["protection"]["put"] == protection.MAIN_PUT].set_index("market")
        for m, r in h5.iterrows():
            add("H5", MAIN[m].name, version, r["net_pp"], "pp of the price in 21 sessions, put minus smaller position",
                r["lo90"], r["hi90"], holds=r["lo90"] > 0)
    return pd.DataFrame(rows)


def power(verdict: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Chance that each test passes on the holdout if the effect is the one of the research sample (before Holm)."""
    main = verdict[~verdict["hypothesis"].str.contains("control")].copy()
    t = np.where(main["lo90"].notna(), main["estimate"] / ((main["hi90"] - main["lo90"]) / 3.29),
                 stats.norm.ppf(main["p_one_sided"].astype(float)))
    right = np.where(main["hypothesis"] == "H5", 1, -1)  # H5 needs a gain, the others a fall
    days = {"H1": "premium", "H2": "forecasts", "H3": "limits", "H4": "sizing", "H5": "protection"}
    have = np.array([tables[days[h]]["days"].median() for h in main["hypothesis"]])
    main["power"] = stats.norm.cdf(right * t * np.sqrt(HOLDOUT_SESSIONS / have) - 1.645)
    return main[["hypothesis", "test", "estimate", "power"]]


def run(name: str, force: bool = False, reason: str = "", cache_dir: Path = DATA, results: Path = RESULTS) -> Path:
    """Computes a sample, writes its tables and, for the holdout, records that it has been scored."""
    guard.require_unscored(name, force, results)
    cuts_file = results / "research" / "cuts.json"
    cuts = None if name == "research" else json.loads(cuts_file.read_text())
    out = compute(name, cuts, cache_dir)
    folder = results / name
    folder.mkdir(parents=True, exist_ok=True)
    used = out.pop("cuts")
    if name == "research":
        cuts_file.write_text(json.dumps(used, indent=2) + "\n")
        out["power"] = power(out["verdicts"], out)
    for key, t in out.items():
        t.to_csv(folder / f"{key}.csv", index=False, float_format="%.6g")
    guard.mark_scored(name, results, reason)
    return folder
