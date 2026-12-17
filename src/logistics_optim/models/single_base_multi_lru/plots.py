"""Matplotlib figures for Model 2. See compute.efficient_solutions for the source table."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from ..single_base_single_lru.plots import (
    plot_efficient_curve,  # noqa: F401 - re-exported, generic over table shape
)

MAX_NAMED_ITEMS = 10


def plot_stock_levels_by_item(table: pd.DataFrame) -> Figure:
    """Each item's stock level vs. cumulative cost — how the marginal
    allocation algorithm spreads the budget across items. Above
    `MAX_NAMED_ITEMS` items, those with the highest stock are named."""
    stock_columns = [c for c in table.columns if c.startswith("stock_level_")]
    highest_stock = table[stock_columns].max().sort_values(ascending=False, kind="stable")
    named = set(highest_stock.index[:MAX_NAMED_ITEMS])
    others = [c for c in stock_columns if c not in named]
    fig, ax = plt.subplots()
    for column in stock_columns:
        if column in named:
            ax.step(table["cumulative_cost"], table[column], where="post", label=column.removeprefix("stock_level_"))
    for number, column in enumerate(others):
        ax.step(
            table["cumulative_cost"],
            table[column],
            where="post",
            color="0.75",
            linewidth=0.6,
            zorder=1,
            label=f"{len(others)} other{'s' if len(others) > 1 else ''}" if number == 0 else None,
        )
    ax.set_xlabel("Cumulative spare-parts cost")
    ax.set_ylabel("Stock level")
    ax.set_title("Stock levels by item vs. cost")
    ax.legend()
    return fig
