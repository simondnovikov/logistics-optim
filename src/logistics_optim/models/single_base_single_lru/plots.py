"""Matplotlib figures for Model 1. See compute.backorder_table for the source table."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure


def plot_efficient_curve(table: pd.DataFrame) -> Figure:
    """Cumulative cost (x) vs. expected backorders (y) — the METRIC efficient curve.

    Generic over any table with `cumulative_cost`/`expected_backorders`
    columns (single-item or multi-item); the title falls back to a generic
    label when there's no single `item` to name.
    """
    fig, ax = plt.subplots()
    ax.plot(table["cumulative_cost"], table["expected_backorders"], marker="o")
    ax.set_xlabel("Cumulative spare-parts cost")
    ax.set_ylabel("Expected backorders, EBO(s)")
    title = f"Efficient curve — {table['item'].iloc[0]}" if "item" in table.columns else "Efficient curve"
    ax.set_title(title)
    return fig


def plot_metrics_vs_stock(table: pd.DataFrame) -> Figure:
    """p(s), R(s), EBO(s), and VBO(s) vs. stock level, stacked, log-scaled y-axes.

    All four decay towards zero as s grows; log scale makes the tail
    behavior legible instead of flattening against the x-axis.
    """
    panels = [
        ("p", "p(s)", "tab:blue"),
        ("backorder_prob", "R(s)", "tab:orange"),
        ("expected_backorders", "EBO(s)", "tab:red"),
        ("backorder_variance", "VBO(s)", "tab:green"),
    ]
    fig, axes = plt.subplots(len(panels), 1, sharex=True, figsize=(6, 10))
    for ax, (column, ylabel, color) in zip(axes, panels, strict=True):
        ax.plot(table.index, table[column], marker="o", color=color)
        ax.set_ylabel(ylabel)
        ax.set_yscale("log")
    axes[-1].set_xlabel("Stock level, s")
    fig.suptitle(f"Metrics vs. stock level — {table['item'].iloc[0]}")
    return fig
