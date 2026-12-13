"""Matplotlib figures for Model 8. See compute.shopping_list for the source table."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from ..single_base_multi_lru.plots import (
    plot_stock_levels_by_item,  # noqa: F401 - re-exported, generic over table shape
)


def plot_availability_curve(table: pd.DataFrame) -> Figure:
    """Cumulative cost (x) vs. aircraft availability (y): the AAM's
    availability curve, one point per step of the shopping list."""
    fig, ax = plt.subplots()
    ax.step(table["cumulative_cost"], table["availability"], where="post", marker="o", markersize=3)
    ax.set_xlabel("Cumulative spare-parts cost")
    ax.set_ylabel("Aircraft availability")
    ax.set_ylim(0, 1)
    ax.set_title("Aircraft availability curve")
    return fig
