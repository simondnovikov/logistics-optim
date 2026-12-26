"""Matplotlib figures for Model 9. See compute.shopping_list for the source table."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from ..depot_multi_site_single_lru.schema import DEPOT
from ..single_site_multi_lru.plots import (
    plot_efficient_curve,  # noqa: F401 - re-exported, generic over table shape
)
from ..single_site_multi_lru.plots import (
    plot_stock_levels_by_item as _plot_stock_levels_by_item,
)


def plot_availability_curve(table: pd.DataFrame) -> Figure:
    """Cumulative cost (x) vs. availability on the evaluation day (y), one
    point per step of the shopping list."""
    fig, ax = plt.subplots()
    ax.plot(table["cumulative_cost"], table["availability"], marker="o", markersize=3)
    ax.set_xlabel("Cumulative spare-parts cost")
    ax.set_ylabel("Availability (1 - expected systems down / systems)")
    ax.set_title("Availability on the evaluation day vs. cost")
    return fig


def plot_stock_levels_by_item(table: pd.DataFrame) -> Figure:
    """Model 2's `plot_stock_levels_by_item` over each item's total stock,
    without the depot's part of it."""
    return _plot_stock_levels_by_item(table.drop(columns=list(_depot_stock_columns(table))))


def _depot_stock_columns(table: pd.DataFrame) -> set[str]:
    """The depot's column of each item. An item may itself be named
    `<name>_depot`, so a column is the depot's only where the one it adds
    `_depot` to is an item's total: of a chain of such names, every second."""
    depot: set[str] = set()
    for column in sorted((c for c in table.columns if c.startswith("stock_level_")), key=len):
        total = column.removesuffix(f"_{DEPOT}")
        if total != column and total in table.columns and total not in depot:
            depot.add(column)
    return depot
