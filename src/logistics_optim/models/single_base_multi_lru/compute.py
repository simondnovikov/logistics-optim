"""Model 2 per-item tables and marginal allocation algorithm.

Reference: Svanberg, Section 2,
equations (2.1)-(2.11), Steps 0-2 of the Marginal Allocation Algorithm.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext

import numpy as np
import pandas as pd

from ...checks import Check, out_of_range
from ..single_base_single_lru.compute import (
    DECIMAL_DIGITS,
    as_work,
    backorder_table,
    basket_for_target,  # noqa: F401 - re-exported, generic over table shape
    check_computable,
    decimal_context,
    finite_or_inf,
    raised_precision_needed,
    table_work,
)
from ..single_base_single_lru.compute import (
    basket_for_availability_targets as _basket_for_availability_targets,
)
from ..single_base_single_lru.compute import precompute as _item_precompute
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


def table_rows(params: SingleBaseMultiLRUInput, *, raised_precision: bool = False) -> int:
    """The most rows `analytic_efficient_solutions` can have, known without
    computing it: one step per stock level of every item, and step 0."""
    return sum(item.max_stock_level for item in params.items) + 1


# The work of one step of the marginal allocation, and of each item's quotient
# within it, in the unit of Model 1's `work`
STEP_WORK = 3.0
QUOTIENT_WORK = 3.5


def allocation_work(steps: float, items: int) -> float:
    """The work of `efficient_solutions` taking `steps` steps over `items` item tables."""
    return steps * (STEP_WORK + QUOTIENT_WORK * items)


def saturated_levels(means: np.ndarray, tails: np.ndarray) -> np.ndarray:
    """About the stock level s beyond which a Poisson pipeline of each of
    `means` has less than its `tails` probability, from P(X > s) ~
    P(X = s + 1) / (1 - mean / (s + 2)) with Stirling's series for the
    factorial; for all of them at once."""
    with np.errstate(all="ignore"):
        target = np.log(np.minimum(tails, 1.0))
        low = means.copy()
        high = means - target + np.sqrt(-2 * means * target) + 1
        for _ in range(30):
            middle = (low + high) / 2
            x = middle + 2
            log_factorial = (x - 0.5) * np.log(x) - x + 0.5 * math.log(2 * math.pi) + 1 / (12 * x)
            log_tail = (
                -means + (middle + 1) * np.log(means) - log_factorial - np.log(np.maximum(1 - means / x, 1e-300))
            )
            above = log_tail > target
            low, high = np.where(above, middle, low), np.where(above, high, middle)
    return np.where((means <= 0) | (tails >= 1), 0.0, np.where(np.isinf(means), np.inf, high))


def saturation(
    costs: list[float], means: list[float], levels: list[float], *, in_decimal: bool = False
) -> tuple[float, float]:
    """About how many steps the marginal allocation over tables of `levels`
    rows past stock 0, at `costs`, of pipelines of `means`, takes before
    the quotients are rounding residue, and what they buy: each item up to
    where its shortage probability is lost in the rounding of the tables'
    arithmetic (`saturated_levels`), scaled by its price over the cheapest
    as the quotients are."""
    saturated = _saturated_levels(costs, means, levels, in_decimal=in_decimal)
    return sum(saturated), sum(cost * level for cost, level in zip(costs, saturated, strict=True))


def _saturated_levels(costs: list[float], means: list[float], levels: list[float], *, in_decimal: bool) -> list[float]:
    # the residue of one minus a distribution function near 1, as measured on Model 1's tables
    rounding = 10.0**-DECIMAL_DIGITS if in_decimal else 5e-17
    with np.errstate(all="ignore"):
        tails = rounding * np.array(costs) / min(costs)
    return np.minimum(np.array(levels, dtype=float), saturated_levels(np.array(means, dtype=float), tails)).tolist()


def allocation_steps(
    costs: list[float], means: list[float], levels: list[float], cost_cap: float, *, in_decimal: bool = False
) -> float:
    """About how many steps the marginal allocation over tables of `levels`
    rows past stock 0, at `costs`, of pipelines of `means`, takes. Until
    `saturation` it buys spares roughly in proportion to what they cost
    together. From there the quotients are rounding residue, and it goes on
    buying one item at a time, until the cap or every table ends: at most
    as many spares as the rest of the cap buys, cheapest first. Then the
    step crossing the cap."""
    saturated = _saturated_levels(costs, means, levels, in_decimal=in_decimal)
    saturated_steps, saturated_cost = sum(saturated), sum(c * s for c, s in zip(costs, saturated, strict=True))
    if saturated_cost >= cost_cap:
        return saturated_steps * cost_cap / saturated_cost + 1
    rest = [level - low for level, low in zip(levels, saturated, strict=True)]
    steps, left = saturated_steps, cost_cap - saturated_cost
    for cost, level in sorted(zip(costs, rest, strict=True)):
        bought = min(level, left / cost)
        steps += bought
        left -= bought * cost
        if left <= 0:
            break
    return min(steps + 1, sum(levels))


def work(params: SingleBaseMultiLRUInput, *, raised_precision: bool = False) -> float:
    """An estimate of the elementary steps `analytic_efficient_solutions(
    params, raised_precision=raised_precision)` takes, known without
    running it: Model 1's `work` for each item's table, and the marginal
    allocation's steps (`allocation_steps`), each forming every item's
    quotient and writing every item's stock."""
    tables = sum(
        table_work(
            as_work(item.max_stock_level + 1),
            in_decimal=raised_precision_needed(_as_model_1(item), raised_precision=raised_precision),
        )
        for item in params.items
    )
    steps = allocation_steps(
        [item.unit_cost for item in params.items],
        [item.arrival_rate * item.mean_repair_time for item in params.items],
        [as_work(item.max_stock_level) for item in params.items],
        params.cost_cap,
        in_decimal=any(
            raised_precision_needed(_as_model_1(item), raised_precision=raised_precision) for item in params.items
        ),
    )
    return finite_or_inf(tables + allocation_work(steps, len(params.items)))


def precompute(raw: object, params: SingleBaseMultiLRUInput, *, raised_precision: bool = False) -> list[Check]:
    """How this input's result will be computed, as a record: every item's
    Model 1 decision, then how the running total is kept. `ValueError` if
    an item cannot be computed at all."""
    raw_items = getattr(raw, "items", [None] * len(params.items))
    checks = [
        check
        for raw_item, item in zip(raw_items, params.items, strict=True)
        for check in _item_precompute(
            raw_item, _as_model_1(item), raised_precision=raised_precision, decimal_values=raised_precision
        )
    ]
    if raised_precision:
        total = Check(
            "precompute",
            "all items",
            "Raised precision was requested.",
            f"Every item table is computed in {DECIMAL_DIGITS}-digit arithmetic and the running total of expected "
            "backorders (Step 2) is kept in that arithmetic, from the tables' unrounded values.",
            "info",
        )
    else:
        total = Check(
            "precompute",
            "all items",
            "No raised precision was requested.",
            "The running total of expected backorders (Step 2) is kept in double precision.",
            "info",
        )
    return [*checks, total]


def postcheck(params: SingleBaseMultiLRUInput, table: pd.DataFrame, *, raised_precision: bool = False) -> list[Check]:
    """What the computed table shows that its reader has to know: a running
    total or a quotient below zero, or a total that goes up, with what would
    remove it."""
    findings = out_of_range(table, {"expected_backorders": (0.0, None), "marginal_value": (0.0, None)})
    rises = table["expected_backorders"].astype(float).diff() > 0
    if rises.any():
        findings.append(
            f"expected_backorders goes up at {int(rises.sum())} of {len(table) - 1} steps, the first at step "
            f"{rises.idxmax()}: a step with a negative quotient was taken."
        )
    if not findings:
        return [Check("postcheck", "all items", "Every value is within its valid range.", "", "info")]
    if raised_precision:
        decision = (
            "These steps lie below what the item tables resolve even in "
            f"{DECIMAL_DIGITS}-digit arithmetic; read them as zero, or lower cost_cap or max_stock_level."
        )
        return [Check("postcheck", "all items", finding, decision, "warning") for finding in findings]
    decision = (
        "This is rounding residue of double-precision arithmetic: in the items' shortage probabilities, which "
        "the paper's quotients are formed from and which are positive, and in the running total, which "
        "subtracts one of them per step. Computing this model at raised precision "
        f"({DECIMAL_DIGITS} digits) removes it up to the items' default max_stock_level."
    )
    return [Check("postcheck", "all items", finding, decision, "warning", True) for finding in findings]


def item_tables(params: SingleBaseMultiLRUInput, *, raised_precision: bool = False) -> dict[str, pd.DataFrame]:
    """Each item's own Model 1-shaped backorder table (items are
    independent, so each is just Model 1 applied per item). `ValueError`,
    before any table is computed, if one of them cannot be. With
    `raised_precision`, every table is computed in decimal arithmetic and
    holds its unrounded `Decimal` values."""
    model_1_inputs = [_as_model_1(item) for item in params.items]
    for item in model_1_inputs:
        check_computable(item)
    return {
        item.item_name: backorder_table(item, raised_precision=raised_precision, decimal_values=raised_precision)
        for item in model_1_inputs
    }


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

    The running total is kept in the arithmetic of the tables' values:
    doubles, or `Decimal` from `item_tables(raised_precision=True)`; the
    returned table holds doubles either way.
    """
    if cost_cap <= 0:
        raise ValueError("cost_cap must be positive")
    if not item_tables:
        raise ValueError("item_tables must not be empty")
    with localcontext(decimal_context()):
        table = _marginal_allocation(item_tables, cost_cap)
    for column in ("marginal_value", "expected_backorders"):
        table[column] = table[column].astype(float)
    return table


def _marginal_allocation(item_tables: dict[str, pd.DataFrame], cost_cap: float) -> pd.DataFrame:
    names = list(item_tables.keys())
    unit_cost = {name: float(table["unit_cost"].iloc[0]) for name, table in item_tables.items()}
    # the quotients are formed in the arithmetic of the tables' values
    in_decimal = isinstance(next(iter(item_tables.values())).loc[0, "shortage_prob"], Decimal)
    divisor = {name: Decimal(cost) if in_decimal else cost for name, cost in unit_cost.items()}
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
            name: item_tables[name].loc[current_stock[name], "shortage_prob"] / divisor[name]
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


def analytic_efficient_solutions(params: SingleBaseMultiLRUInput, *, raised_precision: bool = False) -> pd.DataFrame:
    """`efficient_solutions(item_tables(params), params.cost_cap)`, at
    raised precision if asked."""
    return efficient_solutions(item_tables(params, raised_precision=raised_precision), params.cost_cap)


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
