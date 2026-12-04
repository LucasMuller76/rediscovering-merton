"""Shared visual style for every figure (light surface, print-friendly).

Color roles:

* the three RL algorithms use three categorical hues, in a fixed order that was
  validated as colorblind-safe even when all three share a scatter plot;
* the model-based pathwise reference is not one of the compared RL methods, so it
  takes a neutral gray (a reference role, not a fourth categorical hue);
* theoretical optima are drawn in primary ink.

Every algorithm also has its own marker shape, so identity never relies on
color alone (several of the hues sit below 3:1 contrast on white).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

ALGORITHMS = ("reinforce", "a2c", "ppo", "pathwise")
LABELS = {
    "reinforce": "REINFORCE",
    "a2c": "A2C",
    "ppo": "PPO",
    "pathwise": "Pathwise (model-based)",
}
COLORS = {
    "reinforce": "#257de0",  # categorical slot 1 (blue)
    "a2c": "#f47230",  # slot 2 (orange)
    "ppo": "#00b894",  # slot 3 (aqua)
    "pathwise": "#7a7a7a",  # neutral reference
}
MARKERS = {"reinforce": "o", "a2c": "s", "ppo": "^", "pathwise": "D"}

# Diverging: blue <-> red poles around a neutral gray midpoint (deviation from optimum).
DIVERGING = LinearSegmentedColormap.from_list("merton_diverging", ["#257de0", "#efefef", "#ec4647"])

FULL_WIDTH = 6.3  # inches: text width of a single-column article
LOSS_LINTHRESH = 0.01  # bps: below this the loss axis is linear (MC noise can be < 0)


def apply_style() -> None:
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.titleweight": "medium",
            "axes.titlecolor": INK,
            "axes.titlelocation": "left",
            "axes.labelsize": 8,
            "axes.labelcolor": INK_SECONDARY,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.labelcolor": INK_SECONDARY,
            "ytick.labelcolor": INK_SECONDARY,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "grid.linestyle": "-",
            "lines.linewidth": 1.4,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": 7.5,
            "legend.labelcolor": INK_SECONDARY,
            "legend.handletextpad": 0.4,
            "legend.columnspacing": 1.2,
            "text.color": INK,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "figure.dpi": 150,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "pdf.fonttype": 42,  # embed TrueType fonts (required by most venues)
            "ps.fonttype": 42,
        }
    )


def plain_number(value: float, _pos=None) -> str:
    """Tick label without trailing zeros or scientific notation: 0, 0.01, 1.5, 10."""
    if value == 0:
        return "0"
    return f"{value:.6f}".rstrip("0").rstrip(".") if abs(value) < 1000 else f"{value:,.0f}"


PLAIN = FuncFormatter(plain_number)


def loss_axis(ax, which: str = "y", top: float | None = None) -> None:
    """Welfare-loss axis: symmetric-log, linear within LOSS_LINTHRESH of zero.

    Given ``top`` (the largest value shown), the axis runs from 0 up to the next
    power of ten, so that its last tick is labeled.
    """
    setter = ax.set_yscale if which == "y" else ax.set_xscale
    setter("symlog", linthresh=LOSS_LINTHRESH, linscale=0.4)
    axis = ax.yaxis if which == "y" else ax.xaxis
    axis.set_major_formatter(PLAIN)
    axis.set_minor_locator(mpl.ticker.NullLocator())
    if top is not None:
        limit = 10.0 ** math.ceil(math.log10(top)) if top > 0 else 1.0
        (ax.set_ylim if which == "y" else ax.set_xlim)(0, limit)


def errorbar(
    ax,
    x,
    y,
    low,
    high,
    algo: str,
    *,
    label: bool = True,
    size: float = 4.5,
    hollow: bool = False,
    horizontal: bool = False,
    **kw,
):
    """IQM with a 95% CI whisker, in the algorithm's color and marker, ringed by the surface.

    A hollow marker (surface fill, colored edge) marks a variant of the same algorithm.
    The CI (``low``, ``high``) bounds y, or x when ``horizontal``.
    """
    if horizontal:
        x, low, high = (np.asarray(v, dtype=float) for v in (x, low, high))
        whisker = {"xerr": np.vstack([np.nan_to_num(x - low), np.nan_to_num(high - x)])}
    else:
        y, low, high = (np.asarray(v, dtype=float) for v in (y, low, high))
        whisker = {"yerr": np.vstack([np.nan_to_num(y - low), np.nan_to_num(high - y)])}
    if hollow:
        face = {"mfc": SURFACE, "mec": COLORS[algo], "mew": 1.0}
    else:
        face = {"mec": SURFACE, "mew": 0.7}
    return ax.errorbar(
        x,
        y,
        **whisker,
        fmt=MARKERS[algo],
        color=COLORS[algo],
        ms=size,
        elinewidth=0.9,
        capsize=0,
        label=LABELS[algo] if label else None,
        **{"zorder": 3, **face, **kw},
    )


def dodge(n_series: int, width: float) -> np.ndarray:
    """Symmetric offsets that spread ``n_series`` markers over ``width``."""
    if n_series == 1:
        return np.zeros(1)
    return np.linspace(-width / 2, width / 2, n_series)


def figure_legend(fig, handles, labels, ncol: int | None = None, y: float = 1.02) -> None:
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol or len(handles),
        handlelength=1.6,
    )


def legend_y(fig, gap: float = 0.3) -> float:
    """Height (figure fraction) a fixed ``gap`` in inches above the top of the axes.

    Keeps a figure legend just clear of the panel titles whatever the figure's height.
    """
    top = max(ax.get_position().y1 for ax in fig.axes)
    return top + gap / fig.get_figheight()


def save(fig, name: str, pdf_dir: Path, png_dir: Path | None = None) -> list[Path]:
    """Save a vector PDF (for the paper) and optionally a PNG (for the README).

    The PDF carries no creation date, so regenerating an unchanged figure gives a
    byte-identical file (and no spurious diff in version control).
    """
    pdf_dir = Path(pdf_dir)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    paths = [pdf_dir / f"{name}.pdf"]
    fig.savefig(paths[0], metadata={"CreationDate": None})
    if png_dir is not None:
        png_dir = Path(png_dir)
        png_dir.mkdir(parents=True, exist_ok=True)
        paths.append(png_dir / f"{name}.png")
        fig.savefig(paths[-1])
    plt.close(fig)
    return paths
