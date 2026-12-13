"""Shared chart style for the notebooks: one palette, thin marks, recessive axes."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Categorical slots, always assigned in this order (never cycled or re-sorted).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN]
GREY = "#9c9c9c"           # baselines and reference lines
TEXT, TEXT_2 = "#191919", "#666666"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # blue, light -> dark

# Fixed colours per model, so a model keeps its colour in every chart.
MODEL_COLORS = {"LightGBM": BLUE, "XGBoost": ORANGE, "Logistic": AQUA, "Rules score": YELLOW, "Random": GREY}


def use_style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "figure.facecolor": "white",
        "axes.facecolor": "white", "axes.edgecolor": "#cccccc", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "axes.grid.axis": "y", "grid.color": "#ececec", "grid.linewidth": 0.8,
        "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.labelcolor": TEXT_2, "axes.labelsize": 10,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "text.color": TEXT, "lines.linewidth": 2, "lines.markersize": 6,
        "legend.frameon": False, "legend.fontsize": 9,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
    })


def pct(ax, axis="y", decimals=0):
    fmt = mpl.ticker.PercentFormatter(1.0, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def rate_bars(ax, labels, rates, counts, base_rate, title, lo=None, hi=None):
    """Sign-up rate per group: bars from zero, optional 95% whiskers, base-rate line, counts under labels."""
    x = np.arange(len(labels))
    ax.bar(x, rates, width=0.6, color=BLUE, edgecolor="white", linewidth=2)
    if lo is not None:
        ax.errorbar(x, rates, yerr=[np.asarray(rates) - lo, np.asarray(hi) - rates],
                    fmt="none", ecolor=TEXT_2, elinewidth=1, capsize=3)
    ax.axhline(base_rate, color=GREY, linestyle="--", linewidth=1)
    ax.text(len(labels) - 0.5, base_rate, f" base {base_rate:.1%}", va="bottom", ha="right",
            color=TEXT_2, fontsize=8)
    ax.set_xticks(x, [f"{l}\nn={c:,}" for l, c in zip(labels, counts)], fontsize=8)
    ax.set_title(title)
    ax.set_ylim(0, None)
    pct(ax, decimals=1)


def short(x: float) -> str:
    """Compact number for bin labels: 1234 -> 1.2k, 56000 -> 56k."""
    a = abs(x)
    if a >= 1e6:
        return f"{x / 1e6:.1f}M"
    if a >= 1e4:
        return f"{x / 1e3:.0f}k"
    if a >= 1e3:
        return f"{x / 1e3:.1f}k"
    return f"{x:.0f}"


def bin_labels(intervals, lo_limit) -> list[str]:
    """Readable quantile-bin labels; the first bin starts at the data minimum, not qcut's padded edge."""
    return [f"{short(max(iv.left, lo_limit))}–{short(iv.right)}" for iv in intervals]


def save(fig, name: str):
    """Save a figure to reports/figures/<name>.png and close it in script mode."""
    from src import config
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / f"{name}.png", bbox_inches="tight")
    if plt.get_backend().lower() == "agg":
        plt.close(fig)
    return fig
