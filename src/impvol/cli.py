"""Command line: impvol report."""
import argparse
import logging

from . import report


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="impvol", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("report", help="one ticker against its implied volatility index, SPY and VIX by default")
    report.add_arguments(r)
    r.set_defaults(func=report.run)
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    args.func(args)
    return 0
