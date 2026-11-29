"""The user's IEEE chart format, kept in one place (spec FG1, FG2).

The definitions below are the current ones of plot_test_metrics.ipynb (IEEE_RC, bar style,
Figs 6.10/6.11) and statistical_test.ipynb (line style, Fig 6.12; heat map, Fig 6.9). No
notebook defines its own style: every chart calls apply() and the helpers here (FG2), so a
style change is made once and reaches every figure.

    from common import plot_style as ps
    ps.apply()
    fig = ps.bar_figure(names, mse, mae, xlabel=...)      # Figs 6.10 / 6.11
    ps.save(fig, cfg, "test_metrics_h1_deep")             # results/figures/<name>.png and .pdf
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    import pandas as pd

    from common.config import Config

# --- text, lines, resolution (FG1; plot_test_metrics.ipynb IEEE_RC) ---------------------------
IEEE_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "grid.linewidth": 0.4,
    "hatch.linewidth": 0.4,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}

SINGLE_COLUMN_IN = 3.5   # FG1: IEEE single column, the default width
DOUBLE_COLUMN_IN = 7.16  # FG1: IEEE double column, only when a figure needs it

# --- bar charts (FG1; plot_test_metrics.ipynb) ------------------------------------------------
BAR_STYLE = {
    "MSE": dict(facecolor="0.30", edgecolor="black", hatch=None),
    "MAE": dict(facecolor="0.85", edgecolor="black", hatch="////"),
}
BAR_H = 0.38             # two bars per model -> 0.76 of each 1.0 slot, 0.24 gutter between models
BAR_EDGE_WIDTH = 0.5
VALUE_LABEL_SIZE = 6

# --- line charts (FG1; statistical_test.ipynb) ------------------------------------------------
LINE_RC = {"lines.linewidth": 0.9, "lines.markersize": 3.2}
# Okabe-Ito colour-blind-safe palette. Markers and dash patterns cycle on shorter periods
# than the colours, so every model stays separable in colour and in greyscale print.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
           "#56B4E9", "#8C564B", "#999999", "#000000"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h"]
LINESTYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 1)), (0, (1, 1))]
MARKER_EDGE_WIDTH = 0.7
LINE_GRID = dict(linestyle=":", linewidth=0.5, alpha=0.8)
# FG1: persistence is drawn as a black dashed reference line.
REFERENCE_STYLE = dict(color="#000000", linestyle="--", linewidth=0.9)

# --- heat maps (FG1; statistical_test.ipynb, Fig 6.9) -----------------------------------------
HEATMAP_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 6,
    "axes.labelsize": 6,
    "axes.titlesize": 6,
    "xtick.labelsize": 5,
    "ytick.labelsize": 5,
    "figure.dpi": 300,
    "savefig.dpi": 600,
}
HEATMAP_SIZE_IN = (3.5, 2.9)


def apply() -> None:
    """spec FG2: set the IEEE format for every chart that follows."""
    mpl.rcParams.update(IEEE_RC)


def save(fig: plt.Figure, cfg: Config, name: str) -> tuple[Path, Path]:
    """spec FG1: save as PNG (600 dpi) and PDF with the same base name in results/figures/."""
    from common.paths import figures_dir
    folder = figures_dir(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    png, pdf = folder / f"{name}.png", folder / f"{name}.pdf"
    with mpl.rc_context(IEEE_RC):
        fig.savefig(png)
        fig.savefig(pdf)
    return png, pdf


# --- bar charts: test MSE and MAE per model (Figs 6.10/6.11) ----------------------------------

def bar_figure(labels: Sequence[str], mse: Sequence[float], mae: Sequence[float], xlabel: str,
               width_in: float = SINGLE_COLUMN_IN,
               legend_labels: tuple[str, str] = ("Test MSE", "Test MAE")) -> plt.Figure:
    """One horizontal clustered bar chart, best model on top, as make_group_figure() drew it.

    Rows are drawn in the order given; pass them sorted (e.g. by MSE) as the thesis wants.
    """
    labels = list(labels)
    mse = np.asarray(mse, dtype="float64")
    mae = np.asarray(mae, dtype="float64")
    # Best model on top: matplotlib grows the y-axis upward, so lay the rows out in reverse.
    y_pos = np.arange(len(labels))[::-1].astype(float)
    fig_h = 0.30 * len(labels) + 0.85   # ~0.30 in per model keeps the y labels from colliding
    top_in, bottom_in = 0.30, 0.44      # strips reserved for the legend and the x-label

    with mpl.rc_context(IEEE_RC):
        fig, ax = plt.subplots(figsize=(width_in, fig_h))
        ax.barh(y_pos + BAR_H / 2, mse, height=BAR_H, linewidth=BAR_EDGE_WIDTH, zorder=3,
                **BAR_STYLE["MSE"])
        ax.barh(y_pos - BAR_H / 2, mae, height=BAR_H, linewidth=BAR_EDGE_WIDTH, zorder=3,
                **BAR_STYLE["MAE"])
        x_hi = float(max(mse.max(), mae.max())) * 1.16
        ax.set_xlim(0, x_hi)
        _annotate(ax, y_pos + BAR_H / 2, mse, 0.015 * x_hi)
        _annotate(ax, y_pos - BAR_H / 2, mae, 0.015 * x_hi)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_ylim(-0.8, len(labels) - 0.2)
        ax.xaxis.grid(True, linestyle=":", color="0.75", zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(direction="out", length=2)
        ax.set_xlabel(xlabel)

        # Legend above the axes: the plot area has no free corner once every bar is labelled.
        handles = [plt.Rectangle((0, 0), 1, 1, linewidth=BAR_EDGE_WIDTH, **BAR_STYLE["MSE"]),
                   plt.Rectangle((0, 0), 1, 1, linewidth=BAR_EDGE_WIDTH, **BAR_STYLE["MAE"])]
        ax.legend(handles, list(legend_labels), loc="lower center", bbox_to_anchor=(0.5, 1.005),
                  bbox_transform=ax.transAxes, ncol=2, frameon=False, handlelength=1.5,
                  handleheight=0.9, columnspacing=1.6)

        # Reserve exactly the measured width of the y tick labels on the left, in inches, so
        # a long name cannot push the tight bounding box past the column width.
        fig.canvas.draw()
        label_in = max(t.get_window_extent().width for t in ax.get_yticklabels()) / fig.dpi
        fig.subplots_adjust(left=(label_in + 0.08) / width_in, right=0.995,
                            top=1 - top_in / fig_h, bottom=bottom_in / fig_h)
    return fig


def _annotate(ax: plt.Axes, y_pos: np.ndarray, values: np.ndarray, pad: float) -> None:
    """Label each bar at its tip."""
    for y, v in zip(y_pos, values):
        ax.text(v + pad, y, f"{v:.2f}", va="center", ha="left", fontsize=VALUE_LABEL_SIZE, zorder=4)


# --- line charts: error against lead time or sampling interval (new figure, Fig 6.12) ---------

def style_for(position: int) -> dict:
    """The line style of the model at `position` (statistical_test.ipynb)."""
    return {
        "color": PALETTE[position % len(PALETTE)],
        "marker": MARKERS[position % len(MARKERS)],
        "linestyle": LINESTYLES[position % len(LINESTYLES)],
        "markerfacecolor": "none",
        "markeredgewidth": MARKER_EDGE_WIDTH,
    }


def line_styles(names: Sequence[str], with_reference: bool = True) -> dict[str, dict]:
    """A style per model, in order. With a reference line, a position that would draw a
    model black and dashed (position 8) is skipped, so no model looks like persistence."""
    styles, position = {}, 0
    for name in names:
        while with_reference and _looks_like_reference(style_for(position)):
            position += 1
        styles[name] = style_for(position)
        position += 1
    return styles


def _looks_like_reference(style: dict) -> bool:
    return (style["color"] == REFERENCE_STYLE["color"]
            and style["linestyle"] == REFERENCE_STYLE["linestyle"])


def line_chart(ax: plt.Axes, x: Sequence[float], series: Mapping[str, Sequence[float]],
               reference: tuple[str, Sequence[float]] | None = None) -> None:
    """Draw one line per model, plus the persistence reference line if given (FG1).

    Call inside `with mpl.rc_context({**IEEE_RC, **LINE_RC})` or after apply() and
    mpl.rcParams.update(LINE_RC); line_figure() does this for a single panel.
    """
    styles = line_styles(list(series), with_reference=reference is not None)
    if reference is not None:
        label, values = reference
        ax.plot(x, values, label=label, **REFERENCE_STYLE)
    for name, values in series.items():
        ax.plot(x, values, label=name, **styles[name])
    ax.set_xticks(list(x))
    ax.grid(True, **LINE_GRID)


def line_figure(x: Sequence[float], series: Mapping[str, Sequence[float]], xlabel: str,
                ylabel: str, reference: tuple[str, Sequence[float]] | None = None,
                width_in: float = SINGLE_COLUMN_IN, height_in: float = 3.1,
                legend_columns: int = 3) -> plt.Figure:
    """One panel with the legend below the axes (as the single-column Fig 6.12 was drawn)."""
    with mpl.rc_context({**IEEE_RC, **LINE_RC}):
        fig, ax = plt.subplots(figsize=(width_in, height_in))
        line_chart(ax, x, series, reference)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        # legend below the axes: with many models an in-axes legend covers the lines
        ax.legend(frameon=False, ncol=legend_columns, loc="upper center",
                  bbox_to_anchor=(0.5, -0.22), handlelength=2.2, columnspacing=1.0,
                  labelspacing=0.3)
        fig.tight_layout(rect=(0, 0.14, 1, 1))
    return fig


# --- heat maps: pairwise p-values (Fig 6.9) ---------------------------------------------------

def heatmap_figure(matrix: pd.DataFrame, title: str, colorbar_label: str = "p-value",
                   axis_label: str = "Model") -> plt.Figure:
    """A p-value heat map exactly as Fig 6.9 (statistical_test.ipynb)."""
    import seaborn as sns

    with mpl.rc_context({**IEEE_RC, **HEATMAP_RC}):
        fig, ax = plt.subplots(figsize=HEATMAP_SIZE_IN)
        hm = sns.heatmap(matrix, ax=ax, cmap="cividis_r", vmin=0, vmax=1, annot=True, fmt=".4f",
                         annot_kws={"size": 3}, linewidths=0.3, linecolor="white",
                         cbar_kws={"label": colorbar_label, "fraction": 0.045, "pad": 0.02})
        ax.set_title(title, pad=4)
        ax.set_xlabel(axis_label, labelpad=2)
        ax.set_ylabel(axis_label, labelpad=2)
        ax.tick_params(axis="x", rotation=35)
        ax.tick_params(axis="y", rotation=0)
        colorbar = hm.collections[0].colorbar
        colorbar.ax.tick_params(labelsize=7)   # keep colour-bar typography consistent
        colorbar.set_label(colorbar_label, size=8)
        fig.tight_layout(pad=0.2)
    return fig
