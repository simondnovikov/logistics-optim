"""Matplotlib figures for Model 6. See compute.lateral_curve for the source table."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from ..depot_multi_base_single_lru.plots import (  # noqa: F401 - re-exported, generic over table shape
    plot_efficient_curve,
    plot_stock_levels_by_location,
)


def plot_lateral_bounds(table: pd.DataFrame) -> Figure:
    """Cumulative cost (x) vs. expected backorders (y) at each total stock:
    under lateral supply, and its two bounds, without laterals (Model 3)
    and the pooled system."""
    fig, ax = plt.subplots()
    cost = table["cumulative_cost"]
    ax.plot(cost, table["expected_backorders_without_laterals"], "--", label="without laterals (upper bound)")
    ax.plot(cost, table["expected_backorders"], "-", label="with lateral supply")
    ax.plot(cost, table["expected_backorders_pooled"], ":", label="pooled system (lower bound)")
    ax.set_xlabel("Cumulative spare-parts cost")
    ax.set_ylabel("Expected backorders at the bases")
    ax.set_title("Expected backorders with lateral supply and its bounds")
    ax.legend()
    return fig
