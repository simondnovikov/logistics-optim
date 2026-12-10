"""Matplotlib figures for Model 3. See compute.efficient_curve for the source table."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from ..single_base_multi_lru.plots import plot_stock_levels_by_item


def plot_efficient_curve(table: pd.DataFrame) -> Figure:
    """Cumulative cost (x) vs. expected backorders (y): the best split of
    each total stock as points, the efficient curve through the `efficient`
    ones as a line."""
    fig, ax = plt.subplots()
    ax.plot(table["cumulative_cost"], table["expected_backorders"], "o", markersize=3, label="best split of each total")
    efficient = table[table["efficient"]]
    ax.plot(efficient["cumulative_cost"], efficient["expected_backorders"], "-", label="efficient curve")
    ax.set_xlabel("Cumulative spare-parts cost")
    ax.set_ylabel("Expected backorders at the bases")
    ax.set_title("Efficient curve")
    ax.legend()
    return fig


def plot_stock_levels_by_location(table: pd.DataFrame) -> Figure:
    """Model 2's `plot_stock_levels_by_item` over the depot's and the bases'
    `stock_level_` columns: how each total stock is split."""
    fig = plot_stock_levels_by_item(table)
    fig.axes[0].set_title("Stock levels at the depot and the bases vs. cost")
    return fig
