"""Matplotlib figures for Model 7. See compute.efficient_designs for the source table."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from ..single_base_single_lru.plots import (
    plot_efficient_curve,  # noqa: F401 - re-exported, generic over table shape
)


def plot_designs(table: pd.DataFrame) -> Figure:
    """Spares, base channels and depot channels of each efficient design vs.
    its cost: how the budget is split between stock and repair capacity."""
    fig, ax = plt.subplots()
    for column, label in [
        ("stock_level", "Spares, y"),
        ("base_channels", "Base repair channels, c_B"),
        ("depot_channels", "Depot repair channels, c_D"),
    ]:
        ax.step(table["cumulative_cost"], table[column], where="post", label=label)
    ax.set_xlabel("Cost of the design")
    ax.set_ylabel("Number")
    ax.set_title(f"Efficient designs — {table['item'].iloc[0]}")
    ax.legend()
    return fig


def plot_availability(table: pd.DataFrame) -> Figure:
    """Availability (the expected share of the fleet operating) and the
    probability that the whole fleet operates, vs. the cost of each
    efficient design."""
    fig, ax = plt.subplots()
    ax.plot(table["cumulative_cost"], table["availability"], marker="o", label="Availability")
    ax.plot(table["cumulative_cost"], table["prob_all_operating"], marker="o", label="P(every system operating)")
    ax.set_xlabel("Cost of the design")
    ax.set_ylabel("Share / probability")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Availability vs. cost — {table['item'].iloc[0]}")
    ax.legend()
    return fig
