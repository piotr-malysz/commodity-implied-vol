"""Command line: impvol data | run --sample research|holdout | figures | report."""
import argparse
import logging
import sys

import pandas as pd

from . import data, guard, report, study
from .config import RESULTS, SAMPLES


def _data(args) -> None:
    table = data.snapshots(args.cache_dir)
    known = RESULTS / "data.csv"
    if known.exists():
        old = pd.read_csv(known).set_index("series")["sha256"]
        table["as_committed"] = table["series"].map(old).eq(table["sha256"])
    print(table.assign(sha256=table["sha256"].str[:12]).to_string(index=False))
    if not known.exists():
        RESULTS.mkdir(exist_ok=True)
        table.to_csv(known, index=False)


def _run(args) -> None:
    folder = study.run(args.sample, args.force, args.reason, args.cache_dir)
    v = pd.read_csv(folder / "verdicts.csv")
    print(v.drop(columns="unit").round(3).to_string(index=False))
    print(f"\ntables: {folder}/")


def _figures(args) -> None:
    from . import figures
    for path in figures.study(args.cache_dir):
        print(path)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="impvol", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    cache = argparse.ArgumentParser(add_help=False)
    cache.add_argument("--cache-dir", type=data.Path, default=data.DATA, help="snapshots of the data (default: data)")
    sub.add_parser("data", parents=[cache], help="download the snapshots and compare them with results/data.csv"
                   ).set_defaults(func=_data)
    r = sub.add_parser("run", parents=[cache], help="H1 to H5 on one sample; the holdout is scored once")
    r.add_argument("--sample", choices=list(SAMPLES), required=True)
    r.add_argument("--force", action="store_true", help="score the holdout again; the rerun is recorded")
    r.add_argument("--reason", default="", help="note for the record of a rerun")
    r.set_defaults(func=_run)
    sub.add_parser("figures", parents=[cache], help="the figures, from the tables").set_defaults(func=_figures)
    one = sub.add_parser("report", help="one ticker against its volatility index, SPY and VIX by default")
    report.add_arguments(one)
    one.set_defaults(func=report.run)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    try:
        args.func(args)
    except (guard.AlreadyScored, guard.NotScoredYet) as refusal:
        print(refusal, file=sys.stderr)
        return 1
    return 0
