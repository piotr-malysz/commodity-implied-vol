"""The holdout is scored once: nobody reads it before, and a second run needs --force and is recorded."""
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from .config import RESULTS, SAMPLES, SCORE_ONCE


class AlreadyScored(RuntimeError):
    pass


class NotScoredYet(RuntimeError):
    pass


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def marker(sample: str, results: Path = RESULTS) -> Path:
    return results / f".scored_{sample}"


def require_unscored(sample: str, force: bool = False, results: Path = RESULTS) -> None:
    if sample in SCORE_ONCE and marker(sample, results).exists() and not force:
        note = marker(sample, results).read_text().strip()
        raise AlreadyScored(f"The {sample} was scored already; a rerun needs --force and is recorded in "
                            f"{marker(sample, results)}:\n{note}")


def mark_scored(sample: str, results: Path = RESULTS, note: str = "") -> None:
    if sample in SCORE_ONCE:
        results.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        with marker(sample, results).open("a", encoding="utf-8") as fh:
            fh.write(f"commit {_commit()} at {stamp}{f' - {note}' if note else ''}\n")


def require_open(last_day, results: Path = RESULTS) -> None:
    """Stops other commands from reading the volatility indexes of oil and gold inside a holdout not yet scored."""
    if str(last_day)[:10] >= SAMPLES["holdout"].start and not marker("holdout", results).exists():
        raise NotScoredYet(f"Data to {str(last_day)[:10]} would read the holdout, which starts on "
                           f"{SAMPLES['holdout'].start} and has not been scored yet")
