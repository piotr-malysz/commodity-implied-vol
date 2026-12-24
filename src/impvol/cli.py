"""Command line: impvol data | report."""
import argparse
import logging

import pandas as pd

from . import data, report
from .config import RESULTS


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


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="impvol", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    cache = argparse.ArgumentParser(add_help=False)
    cache.add_argument("--cache-dir", type=data.Path, default=data.DATA, help="snapshots of the data (default: data)")
    sub.add_parser("data", parents=[cache], help="download the snapshots and compare them with results/data.csv"
                   ).set_defaults(func=_data)
    one = sub.add_parser("report", help="one ticker against its volatility index, SPY and VIX by default")
    report.add_arguments(one)
    one.set_defaults(func=report.run)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    args.func(args)
    return 0
