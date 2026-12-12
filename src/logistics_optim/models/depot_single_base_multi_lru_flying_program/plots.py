"""Matplotlib figures for Model 9. See compute.shopping_list for the source table."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from ..single_base_multi_lru.plots import (
    plot_efficient_curve,  # noqa: F401 - re-exported, generic over table shape
    plot_stock_levels_by_item,  # noqa: F401 - re-exported, reads the stock_level_ columns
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
