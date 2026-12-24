from pathlib import Path

import pandas as pd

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
