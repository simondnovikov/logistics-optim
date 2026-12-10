"""Matplotlib figures for Model 4. See compute.efficient_curve for the source table."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from ..single_base_multi_lru.plots import (
    plot_stock_levels_by_item as _plot_stock_levels_by_item,
)


def plot_efficient_curve(table: pd.DataFrame) -> Figure:
    """Cumulative cost (x) vs. expected backorders (y): each efficient SRU
    solution's curve over the LRU stock as a thin line, the efficient curve
    through the `efficient` points as a thick one."""
    fig, ax = plt.subplots()
    for number, (_, curve) in enumerate(table.groupby("sru_step")):
        ax.plot(
            curve["cumulative_cost"],
            curve["expected_backorders"],
            "-o",
            color="0.75",
            linewidth=0.6,
            markersize=1.5,
            label="one SRU solution, growing LRU stock" if number == 0 else None,
        )
    efficient = table[table["efficient"]]
    ax.plot(efficient["cumulative_cost"], efficient["expected_backorders"], "-o", markersize=3, label="efficient curve")
    ax.set_xlabel("Cumulative spare-parts cost")
    ax.set_ylabel("Expected backorders of the LRU")
    ax.set_title("Efficient curve")
    ax.legend()
    return fig


def plot_stock_levels_by_item(table: pd.DataFrame) -> Figure:
    """Model 2's `plot_stock_levels_by_item` over the `efficient` rows: the
    LRU's and each SRU's stock along the efficient curve."""
    fig = _plot_stock_levels_by_item(table[table["efficient"]])
    fig.axes[0].set_title("Stock levels of the LRU and its SRUs on the efficient curve")
    return fig
