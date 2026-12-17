"""Matplotlib figures for Model 11. See compute.analytic_total_efficient_curve for the source table."""

from __future__ import annotations

import pandas as pd
from matplotlib.figure import Figure

from ..single_base_multi_lru.plots import (
    plot_efficient_curve,  # noqa: F401 - re-exported, generic over table shape
    plot_stock_levels_by_item,
)


def plot_stock_levels_by_family(table: pd.DataFrame) -> Figure:
    """Model 2's `plot_stock_levels_by_item` over every LRU's stock at the
    depot and at each base and every SRU's: where each step's budget went."""
    fig = plot_stock_levels_by_item(table)
    fig.axes[0].set_title("Stock levels by LRU, location and SRU vs. cost")
    return fig
