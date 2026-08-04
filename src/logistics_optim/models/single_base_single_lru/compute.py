"""Model 1 backorder recursion, purchase plan, and target lookups.

Reference: literature/svanberg-sweden.md (private repo), Section 1,
equations (1.3)-(1.23).
"""

from __future__ import annotations

import math

import pandas as pd

from .schema import SingleBaseSingleLRUInput


def backorder_table(params: SingleBaseSingleLRUInput) -> pd.DataFrame:
    """Backorder/purchase table for stock levels s = 0..max_stock_level.

    Row s is the state after s units are owned; buying the s-th unit is what
    moves the system from row s-1 to row s, so rows s >= 1 double as the
    purchase order (this is the single-item degenerate case of the general
    "which item to buy next" sequence later models will produce).
    """
    lam_t = params.arrival_rate * params.mean_repair_time
    s_max = params.max_stock_level

    p = [0.0] * (s_max + 1)
    r = [0.0] * (s_max + 1)
    ebo = [0.0] * (s_max + 1)
    vbo = [0.0] * (s_max + 1)

    p[0] = math.exp(-lam_t)
    r[0] = 1 - p[0]
    ebo[0] = lam_t
    vbo[0] = lam_t

    for s in range(s_max):
        p[s + 1] = lam_t * p[s] / (s + 1)
        r[s + 1] = r[s] - p[s + 1]
        ebo[s + 1] = ebo[s] - r[s]
        vbo[s + 1] = vbo[s] - (ebo[s] + ebo[s + 1]) * (1 - r[s])

    stock_level = pd.RangeIndex(s_max + 1, name="stock_level")
    return pd.DataFrame(
        {
            "item": params.item_name,
            "p": p,
            "shortage_prob": r,
            "fill_rate": [1 - x for x in r],
            "expected_backorders": ebo,
            "backorder_variance": vbo,
            "unit_cost": params.unit_cost,
            "cumulative_cost": [params.unit_cost * s for s in stock_level],
        },
        index=stock_level,
    )


def optimal_stock_level(table: pd.DataFrame, backorder_cost: float) -> int:
    """Smallest s minimizing q*EBO(s) + cumulative_cost(s) (Proposition 1.1).

    `backorder_cost` is q, the cost per grounded aircraft.
    """
    if backorder_cost <= 0:
        raise ValueError("backorder_cost (q) must be positive")
    unit_cost = table["unit_cost"].iloc[0]
    threshold = unit_cost / backorder_cost
    matches = table.index[table["shortage_prob"] <= threshold]
    if len(matches) == 0:
        raise ValueError(
            "no stock level in the tabulated range satisfies R(s) <= c/q; "
            "increase max_stock_level"
        )
    return int(matches[0])


def basket_for_target(
    table: pd.DataFrame,
    *,
    target_ebo: float | None = None,
    budget: float | None = None,
) -> pd.Series:
    """Basket (table row) meeting a target expected-backorder level and/or budget.

    With `target_ebo`, returns the cheapest basket achieving EBO(s) <=
    target_ebo (optionally capped by `budget`). With only `budget`, returns
    the best basket affordable within it.
    """
    if target_ebo is None and budget is None:
        raise ValueError("provide target_ebo and/or budget")

    candidates = table
    if target_ebo is not None:
        candidates = candidates[candidates["expected_backorders"] <= target_ebo]
    if budget is not None:
        candidates = candidates[candidates["cumulative_cost"] <= budget]

    if candidates.empty:
        raise ValueError("no stock level in the tabulated range satisfies the target(s)")

    return candidates.iloc[0] if target_ebo is not None else candidates.iloc[-1]
