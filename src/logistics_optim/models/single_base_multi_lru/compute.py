"""Model 2 per-item tables and marginal allocation algorithm.

Reference: Svanberg, Section 2,
equations (2.1)-(2.11), Steps 0-2 of the Marginal Allocation Algorithm.
"""

from __future__ import annotations

import pandas as pd

from ..single_base_single_lru.compute import (
    backorder_table,
    basket_for_target,  # noqa: F401 - re-exported, generic over table shape
    check_computable,
)
from ..single_base_single_lru.compute import (
    basket_for_availability_targets as _basket_for_availability_targets,
)
from ..single_base_single_lru.compute import input_warnings as _item_warnings
from ..single_base_single_lru.schema import SingleBaseSingleLRUInput
from .schema import LRUItem, SingleBaseMultiLRUInput


def _as_model_1(item: LRUItem) -> SingleBaseSingleLRUInput:
    return SingleBaseSingleLRUInput(
        arrival_rate=item.arrival_rate,
        mean_repair_time=item.mean_repair_time,
        unit_cost=item.unit_cost,
        max_stock_level=item.max_stock_level,
        item_name=item.item_name,
    )


def table_rows(params: SingleBaseMultiLRUInput) -> int:
    """The most rows `analytic_efficient_solutions` can have, known without
    computing it: one step per stock level of every item, and step 0."""
    return sum(item.max_stock_level for item in params.items) + 1


def input_warnings(params: SingleBaseMultiLRUInput) -> list[str]:
    """What a reader of this input's result has to be told: every item's
    Model 1 limitations that apply without stopping the model. `ValueError`
    if one of them does stop it."""
    return [warning for item in params.items for warning in _item_warnings(_as_model_1(item))]


def item_tables(params: SingleBaseMultiLRUInput) -> dict[str, pd.DataFrame]:
    """Each item's own Model 1-shaped backorder table (items are
    independent, so each is just Model 1 applied per item). `ValueError`,
    before any table is computed, if one of them cannot be."""
    model_1_inputs = [_as_model_1(item) for item in params.items]
    for item in model_1_inputs:
        check_computable(item)
    return {item.item_name: backorder_table(item) for item in model_1_inputs}


def efficient_solutions(item_tables: dict[str, pd.DataFrame], cost_cap: float) -> pd.DataFrame:
    """The Marginal Allocation Algorithm (Section 2.2, Steps 0-2).

    Takes per-item tables directly (not the schema) so the same algorithm
    works on analytic or simulated item tables. One row per step (index
    `step`): `item_purchased`, `marginal_value` (the canceled R_j(s_j)/c_j
    quotient), `cumulative_cost`, `expected_backorders`, and one
    `stock_level_<item_name>` column per item. Step 0 is the all-zero
    starting point.

    Matches the paper's termination rule exactly: a step that pushes
    cumulative cost to/past `cost_cap` is still generated and included, then
    the algorithm stops. It also stops early if every item has exhausted its
    own tabulated `max_stock_level` before `cost_cap` is reached — increase
    that item's `max_stock_level` if more steps are needed.
    """
    if cost_cap <= 0:
        raise ValueError("cost_cap must be positive")
    if not item_tables:
        raise ValueError("item_tables must not be empty")

    names = list(item_tables.keys())
    unit_cost = {name: float(table["unit_cost"].iloc[0]) for name, table in item_tables.items()}
    max_level = {name: int(table.index.max()) for name, table in item_tables.items()}
    current_stock = dict.fromkeys(names, 0)

    total_cost = 0.0
    total_ebo = sum(table.loc[0, "expected_backorders"] for table in item_tables.values())

    def stock_columns() -> dict[str, int]:
        return {f"stock_level_{name}": current_stock[name] for name in names}

    rows = [
        {
            "step": 0,
            "item_purchased": None,
            "marginal_value": float("nan"),
            "cumulative_cost": total_cost,
            "expected_backorders": total_ebo,
            **stock_columns(),
        }
    ]

    step = 0
    while True:
        quotients = {
            name: item_tables[name].loc[current_stock[name], "shortage_prob"] / unit_cost[name]
            for name in names
            if current_stock[name] < max_level[name]
        }
        if not quotients:
            break

        best_name = max(quotients, key=quotients.get)
        r_before = item_tables[best_name].loc[current_stock[best_name], "shortage_prob"]

        current_stock[best_name] += 1
        total_cost += unit_cost[best_name]
        total_ebo -= r_before
        step += 1

        rows.append(
            {
                "step": step,
                "item_purchased": best_name,
                "marginal_value": quotients[best_name],
                "cumulative_cost": total_cost,
                "expected_backorders": total_ebo,
                **stock_columns(),
            }
        )

        if total_cost >= cost_cap:
            break

    return pd.DataFrame(rows).set_index("step")


def analytic_efficient_solutions(params: SingleBaseMultiLRUInput) -> pd.DataFrame:
    """Convenience: `efficient_solutions(item_tables(params), params.cost_cap)`."""
    return efficient_solutions(item_tables(params), params.cost_cap)


def optimal_solution(table: pd.DataFrame, backorder_cost: float) -> pd.Series:
    """Proposition 2.1/2.2: the efficient solution for a cost-per-grounded-
    aircraft `q`. The marginal quotient sequence is non-increasing across
    steps (each item's own quotients decrease, and every step picks the
    current maximum), so this is the last step whose canceled quotient was
    still >= 1/q.
    """
    if backorder_cost <= 0:
        raise ValueError("backorder_cost (q) must be positive")
    threshold = 1 / backorder_cost
    eligible = table[table["marginal_value"] >= threshold]
    if eligible.empty:
        return table.iloc[0]
    return eligible.iloc[-1]


def basket_for_availability_targets(
    table: pd.DataFrame,
    number_of_systems: int,
    availability_targets: list[float],
) -> pd.DataFrame:
    """Same as Model 1's function of the same name, with the output's
    `stock_level` column renamed to `step` — Model 2 doesn't have a single
    scalar stock level (see the per-item `stock_level_<item_name>` columns
    on `table` instead)."""
    baskets = _basket_for_availability_targets(table, number_of_systems, availability_targets)
    return baskets.rename(columns={"stock_level": "step"})
