"""Matplotlib figures for Model 1. See compute.backorder_table for the source table."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure


def plot_efficient_curve(table: pd.DataFrame) -> Figure:
    """Cumulative cost (x) vs. expected backorders (y) — the METRIC efficient curve."""
    fig, ax = plt.subplots()
    ax.plot(table["cumulative_cost"], table["expected_backorders"], marker="o")
    ax.set_xlabel("Cumulative spare-parts cost")
    ax.set_ylabel("Expected backorders, EBO(s)")
    ax.set_title(f"Efficient curve — {table['item'].iloc[0]}")
    return fig


def plot_metrics_vs_stock(table: pd.DataFrame) -> Figure:
    """EBO(s), shortage probability R(s), and Var[BO(s)] vs. stock level, stacked."""
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6, 8))
    axes[0].plot(table.index, table["expected_backorders"], marker="o")
    axes[0].set_ylabel("EBO(s)")
    axes[1].plot(table.index, table["shortage_prob"], marker="o", color="tab:orange")
    axes[1].set_ylabel("R(s)")
    axes[2].plot(table.index, table["backorder_variance"], marker="o", color="tab:green")
    axes[2].set_ylabel("VBO(s)")
    axes[2].set_xlabel("Stock level, s")
    fig.suptitle(f"Metrics vs. stock level — {table['item'].iloc[0]}")
    return fig
