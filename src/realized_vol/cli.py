import argparse
import logging
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .data import load_market_data
from .estimators import annualized_vol_pct, build_results
from .forecast import FULL_FEATURES, evaluate_forecasts, fit_har, mincer_zarnowitz_log
from .plotting import plot_vol_vs_vix

log = logging.getLogger("realized_vol")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = Config()
    parser = argparse.ArgumentParser(description="OHLC realized volatility estimators compared with VIX.")
    parser.add_argument("--ticker", default=defaults.ticker)
    parser.add_argument("--vix-ticker", default=defaults.vix_ticker)
    parser.add_argument("--start", default=defaults.start)
    parser.add_argument("--end", default=defaults.end, help="exclusive end date")
    parser.add_argument("--window", type=int, default=defaults.window)
    parser.add_argument("--har-horizon", type=int, default=defaults.har_horizon)
    parser.add_argument("--spread-method", choices=["none", "tick", "corwin_schultz"], default=defaults.spread_method)
    parser.add_argument("--tick-size", type=float, default=defaults.tick_size)
    parser.add_argument("--oos-min-train", type=int, default=defaults.oos_min_train)
    parser.add_argument("--oos-refit-every", type=int, default=defaults.oos_refit_every)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data"),
        help="price snapshots are stored here and reused, so reruns see the same data (default: data)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> Config:
    names = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in vars(args).items() if k in names})


def format_report(res: pd.DataFrame, full: pd.DataFrame, cfg: Config) -> str:
    lines = []
    m_cc = float((res["r_cc"] ** 2).mean())
    m_daily = float(res["var_daily"].mean())
    lines += [
        f"Period {res.index[0].date()} .. {res.index[-1].date()}, {len(res)} sessions, "
        f"spread method: {cfg.spread_method}",
        f"Mean annualized vol: close-to-close {annualized_vol_pct(m_cc):.1f}%, "
        f"GK + overnight {annualized_vol_pct(m_daily):.1f}% (variance ratio {m_daily / m_cc:.2f})",
        f"Mean VIX {res['vix'].mean():.1f}, mean RV over next {cfg.window} sessions {res['rv_fwd'].mean():.1f}",
        f"VIX minus forward RV: mean {res['vrp_vol'].mean():.1f} pp, median {res['vrp_vol'].median():.1f} pp, "
        f"VIX above forward RV in {(res['vrp_vol'] > 0).mean():.0%} of sessions",
        "",
        f"Forecasting RV over the next {cfg.window} sessions, log Mincer-Zarnowitz (ideal: a=0, b=1):",
    ]
    candidates = [
        ("vix", "VIX"),
        ("rv_yz_roll", f"Yang-Zhang {cfg.window}d"),
        ("rv_gk_roll", f"GK + overnight {cfg.window}d"),
        ("rv_cc_roll", f"close-to-close {cfg.window}d"),
    ]
    for column, name in candidates:
        mz = mincer_zarnowitz_log(res[column], res["rv_fwd"])
        lines.append(f"  {name:24s} a={mz.intercept:6.2f}  b={mz.slope:5.2f}  R2={mz.r2:.2f}  n={mz.n}")

    try:
        fit = fit_har(full, cfg.har_horizon, FULL_FEATURES, cfg.start, cfg.end)
    except ImportError:
        lines.append("\nstatsmodels is not installed: skipping in-sample HAR")
    else:
        table = pd.DataFrame({"coef": fit.params, "t": fit.tvalues}).round(3)
        multiplier = np.exp(-0.01 * (fit.params["r_neg_d"] + fit.params["r_neg_w"] / 5))
        lines += [
            "",
            f"In-sample log-HAR with leverage and volume, horizon {cfg.har_horizon} sessions, Newey-West t-stats:",
            table.to_string(),
            f"  R2 = {fit.rsquared:.3f}, n = {int(fit.nobs)}",
            f"  A 1% down day scales the forecast variance by {multiplier:.2f}",
        ]

    oos = evaluate_forecasts(full, cfg.har_horizon, cfg.oos_min_train, cfg.oos_refit_every, cfg.start, cfg.end)
    lines += [
        "",
        f"Out-of-sample forecasts of mean daily variance over the next {cfg.har_horizon} sessions "
        f"(expanding window, refit every {cfg.oos_refit_every} sessions, lower QLIKE is better;",
        f" Diebold-Mariano t with Newey-West lags = {cfg.har_horizon}, t > 0: worse than HAR):",
        oos.round(3).to_string(),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    cfg = config_from_args(args)

    full = build_results(load_market_data(cfg, args.cache_dir), cfg)
    res = full.loc[(full.index >= pd.Timestamp(cfg.start)) & (full.index < pd.Timestamp(cfg.end))]
    if res.empty:
        raise SystemExit("No sessions in the requested period")

    report = format_report(res, full, cfg)
    print(report)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.output_dir / "results.csv")
    (args.output_dir / "report.txt").write_text(report + "\n", encoding="utf-8")
    if not args.no_plot:
        path = plot_vol_vs_vix(res, cfg.ticker, cfg.window, args.output_dir / "realized_vol_vs_vix.png")
        log.info("Saved %s", path)
    return 0
