"""The figures of the study, drawn from the tables in results/, and the chart of the one-ticker report."""
from pathlib import Path

import numpy as np
import pandas as pd

from . import forecast, guard, limits, protection, sizing
from .config import ANNUALIZATION, BOOK, DATA, FIGURES, MAIN, MONTH, RESULTS, SAMPLES, Config
from .data import load_market
from .estimators import build_results

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
SERIES = ["#eb6834", "#2a78d6", "#1baf7a"]
POSITIVE = "#2a78d6"
NEGATIVE = "#e34948"


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def plot_vol_vs_vix(results: pd.DataFrame, ticker: str, window: int, path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12}
    )
    fig.patch.set_facecolor(SURFACE)
    _style(top)
    _style(bottom)

    series = [
        ("vix", "VIX (implied, next 30 days)"),
        ("rv_yz_roll", f"Yang-Zhang RV, last {window} sessions"),
        ("rv_fwd", f"Close-to-close RV, next {window} sessions"),
    ]
    linewidth = 1.8 if len(results) < 1000 else 1.0
    for (column, label), color in zip(series, SERIES, strict=True):
        top.plot(results.index, results[column], color=color, linewidth=linewidth, label=label)
    top.set_ylabel("annualized volatility, %", color=INK_SECONDARY, fontsize=9)
    top.set_title(f"{ticker}: realized volatility vs VIX", loc="left", color=INK, fontsize=12, pad=26)
    top.legend(
        frameon=False, fontsize=9, labelcolor=INK_SECONDARY, loc="lower left", bbox_to_anchor=(-0.01, 1), ncols=3
    )

    vrp = results["vrp_vol"]
    bottom.fill_between(results.index, vrp, 0, where=vrp >= 0, color=POSITIVE, alpha=0.35, lw=0, interpolate=True)
    bottom.fill_between(results.index, vrp, 0, where=vrp < 0, color=NEGATIVE, alpha=0.35, lw=0, interpolate=True)
    bottom.plot(results.index, vrp, color=INK_SECONDARY, linewidth=0.8)
    bottom.axhline(0, color=INK_SECONDARY, linewidth=0.8)
    bottom.set_ylabel("VIX minus forward RV, pp", color=INK_SECONDARY, fontsize=9)
    bottom.set_title(
        "Volatility risk premium (positive: VIX overstated future volatility)",
        loc="left",
        color=INK_SECONDARY,
        fontsize=10,
    )
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


BLUE, ORANGE, QUIET = "#2a78d6", "#eb6834", "#a3a19a"


def gains(folder: Path) -> pd.DataFrame:
    """What implied volatility gains in each use, positive when it is better, with 90% intervals.

    For the two Diebold-Mariano tests the interval is the change plus or minus 1.645 standard errors. A change d in the
    loss of a limit is worth as much as a limit changed by exp(d) - 1."""
    t = {name: pd.read_csv(folder / f"{name}.csv").query("version == 'all'") for name in
         ("forecasts", "limits", "sizing", "protection")}
    rows = []

    def add(use, label, gain, lo, hi):
        rows.append({"use": use, "test": label, "gain": gain, "lo90": min(lo, hi), "hi90": max(lo, hi)})

    f = t["forecasts"][t["forecasts"]["model"] == "HAR + implied"].set_index(["market", "horizon"])
    b = t["limits"][(t["limits"]["model"] == limits.IMPLIED) & (t["limits"]["index_age"] == "same day")]
    b = b.set_index(["market", "side"])
    for m, market in MAIN.items():
        for h in (5, MONTH):
            x, se = f.loc[(m, h), "against_har"], abs(f.loc[(m, h), "against_har"] / f.loc[(m, h), "t"])
            add("forecast", f"{market.name}, {h} sessions", -100 * x, -100 * (x - 1.645 * se), -100 * (x + 1.645 * se))
        for side in limits.SIDES:
            r = b.loc[(m, side)]
            x, se = r["loss_minus_model"], abs(r["loss_minus_model"] / r["t_model"])
            tighter = (100 * (1 - np.exp(d)) for d in (x, x - 1.645 * se, x + 1.645 * se))
            add("limits", f"{market.name}, {side}", *tighter)
    for book, g in t["sizing"].groupby("book"):
        g = g.set_index("model")
        base = g.loc[sizing.RULE, "vol_of_vol"]
        r = g.loc[sizing.IMPLIED]
        add("sizing", f"{book} book".capitalize(), *(-100 * r[k] / base for k in ("change", "lo90", "hi90")))
    p = t["protection"][t["protection"]["put"] == protection.MAIN_PUT].set_index("market")
    for m, market in MAIN.items():
        add("protection", f"{market.name}, 90% put", *(p.loc[m, k] for k in ("net_pp", "lo90", "hi90")))
    return pd.DataFrame(rows)


PANELS = {
    "forecast": "Forecast: loss lower than HAR's, %",
    "limits": "One-day limits: gain over the GARCH's, % of the limit",
    "sizing": "Position sizes: steadier risk than with the 60-day rule, %",
    "protection": "Protection: what a put pays minus its price, pp",
}


def plot_uses(samples: dict[str, pd.DataFrame], path: Path) -> Path:
    """One panel per use: the gain in each sample, positive when implied volatility is the better choice."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shape = {"height_ratios": [4, 2.4], "hspace": 0.42, "wspace": 0.42}
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), gridspec_kw=shape)
    fig.patch.set_facecolor(SURFACE)
    looks = {"research": (QUIET, "Research sample, 2007 to 2018"), "holdout": (BLUE, "Holdout, 2019 to November 2026")}
    for ax, (use, title) in zip(axes.flat, PANELS.items(), strict=True):
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.axvline(0, color=INK_SECONDARY, linewidth=1.0)
        ax.set_title(title, loc="left", color=INK, fontsize=10.5)
        for k, (name, table) in enumerate(samples.items()):
            g = table[table["use"] == use].reset_index(drop=True)
            y = -np.arange(len(g)) - (k - (len(samples) - 1) / 2) * 0.3
            color, label = looks[name]
            ax.hlines(y, g["lo90"], g["hi90"], color=color, linewidth=2.2, alpha=0.85)
            ax.plot(g["gain"], y, "o", markersize=8, color=color, markeredgecolor=SURFACE, markeredgewidth=1.5,
                    label=label)
        ax.set_yticks(-np.arange(len(g)), g["test"], color=INK, fontsize=9.5)
        ax.set_ylim(-len(g) + 0.45, 0.55)
        ax.tick_params(axis="y", length=0)
        ax.locator_params(axis="x", nbins=6)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9.5, labelcolor=INK_SECONDARY, loc="upper left", ncols=2,
               bbox_to_anchor=(0.01, 0.995))
    fig.text(0.91, 0.977, "right of zero: implied volatility is the better choice", ha="right", va="top",
             color=INK_SECONDARY, fontsize=9.5)
    return _save(fig, path)


def _save(fig, path: Path) -> Path:
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_premium(results: dict[str, pd.DataFrame], path: Path) -> Path:
    """The index and the volatility of the 21 sessions that followed, on a log scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(results)
    fig, axes = plt.subplots(n, 1, figsize=(11, 3.1 * n), sharex=True, gridspec_kw={"hspace": 0.2})
    fig.patch.set_facecolor(SURFACE)
    for ax, (ticker, res) in zip(np.atleast_1d(axes), results.items(), strict=True):
        _style(ax)
        d = res.loc[res["vix"].first_valid_index() :, ["vix", "rv_fwd"]]
        index = MAIN[ticker].index.removesuffix("CLS")
        ax.plot(d.index, d["rv_fwd"], color=ORANGE, linewidth=1.1, label="volatility of the next 21 sessions")
        ax.plot(d.index, d["vix"].interpolate(limit=3), color=BLUE, linewidth=1.3, label="implied volatility index")
        ax.set_yscale("log")
        ticks = [t for t in (5, 10, 20, 40, 80, 160, 320) if d.min().min() * 0.9 < t < d.max().max() * 1.1]
        ax.set_yticks(ticks, [f"{t}%" for t in ticks])
        ax.minorticks_off()
        ax.set_title(f"{MAIN[ticker].name}: {index} and {ticker}", loc="left", color=INK, fontsize=10.5)
        ax.margins(x=0.01)
        _mark_holdout(ax, d.index[-1])
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=9.5, labelcolor=INK_SECONDARY, loc="lower right",
                                  bbox_to_anchor=(1.0, 1.0), ncols=2)
    return _save(fig, path)


def _mark_holdout(ax, last_day) -> None:
    start = pd.Timestamp(SAMPLES["holdout"].start)
    if last_day > start:
        ax.axvspan(start, last_day, color=INK, alpha=0.04, lw=0)
        ax.text(start, ax.get_ylim()[1], " holdout", color=INK_SECONDARY, fontsize=9, va="top")


def plot_book(traded: dict[tuple[str, str], pd.DataFrame], start: str, path: Path) -> Path:
    """Realized volatility of the long-only book over the past 21 sessions, by the way its positions are sized."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 3.6))
    fig.patch.set_facecolor(SURFACE)
    _style(ax)
    for model, color, label in ((sizing.RULE, ORANGE, "positions sized by the 60-day volatility"),
                                (sizing.IMPLIED, BLUE, "positions sized by OVX and GVZ")):
        r = traded["long-only", model]["ret"]
        vol = np.sqrt(ANNUALIZATION * (r**2).rolling(MONTH).mean()).loc[start:]
        ax.plot(vol.index, vol, color=color, linewidth=1.3, label=label)
    ax.set_yscale("log")
    ticks = [0.1, 0.2, 0.4, 0.8]
    ax.set_yticks(ticks, [f"{t:.0%}" for t in ticks])
    ax.minorticks_off()
    ax.margins(x=0.01)
    ax.set_title("Long-only book: volatility over the past 21 sessions", loc="left", color=INK, fontsize=10.5, pad=26)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK_SECONDARY, loc="lower left", bbox_to_anchor=(-0.01, 1.0),
              ncols=2)
    return _save(fig, path)


def study(cache_dir: Path = DATA, results: Path = RESULTS, folder: Path = FIGURES) -> list[Path]:
    """Every figure for the samples scored so far."""
    scored = [s for s in SAMPLES if (results / s / "verdicts.csv").exists()]
    end = SAMPLES["holdout" if guard.marker("holdout", results).exists() else "research"].end
    data = {t: build_results(load_market(t, end, cache_dir), Config()) for t in BOOK}
    traded = sizing.books(data, forecast.study(data, horizons=(5,)))
    return [plot_uses({s: gains(results / s) for s in scored}, folder / "four_uses.png"),
            plot_book(traded, SAMPLES[scored[-1]].start, folder / "book_volatility.png"),
            plot_premium({t: data[t] for t in MAIN}, folder / "premium.png")]
