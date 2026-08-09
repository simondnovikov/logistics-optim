"""Matplotlib figures for Model 2. See compute.efficient_solutions for the source table."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from ..single_base_single_lru.plots import (
    plot_efficient_curve,  # noqa: F401 - re-exported, generic over table shape
)


def plot_stock_levels_by_item(table: pd.DataFrame) -> Figure:
    """Each item's stock level vs. cumulative cost — how the marginal
    allocation algorithm spreads the budget across items."""
    stock_columns = [c for c in table.columns if c.startswith("stock_level_")]
    fig, ax = plt.subplots()
    for column in stock_columns:
        item_name = column.removeprefix("stock_level_")
        ax.step(table["cumulative_cost"], table[column], where="post", label=item_name)
    ax.set_xlabel("Cumulative spare-parts cost")
    ax.set_ylabel("Stock level")
    ax.set_title("Stock levels by item vs. cost")
    ax.legend()
    return fig
