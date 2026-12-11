"""Matplotlib figures for Model 5. See compute.analytic_efficient_curve for the source table."""

from __future__ import annotations

import pandas as pd
from matplotlib.figure import Figure

from ..single_base_single_lru_multi_sru.plots import (
    plot_efficient_curve as _plot_efficient_curve,
)
from ..single_base_single_lru_multi_sru.plots import (
    plot_stock_levels_by_item as _plot_stock_levels_by_item,
)


def plot_efficient_curve(table: pd.DataFrame) -> Figure:
    """Model 4's `plot_efficient_curve`: each SRU solution's best split of
    a growing LRU stock as a thin line, the efficient curve through the
    `efficient` points as a thick one."""
    fig = _plot_efficient_curve(table)
    fig.axes[0].set_ylabel("Expected backorders at the bases")
    return fig


def plot_stock_levels(table: pd.DataFrame) -> Figure:
    """Model 4's `plot_stock_levels_by_item`: the LRU's stock at the depot
    and at each base, and each SRU's, along the efficient curve."""
    fig = _plot_stock_levels_by_item(table)
    fig.axes[0].set_title("Stock levels at the depot, the bases and of the SRUs on the efficient curve")
    return fig
