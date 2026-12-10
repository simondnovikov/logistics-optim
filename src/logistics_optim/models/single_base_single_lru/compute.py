"""Model 1 backorder recursion, purchase plan, and target lookups.

Reference: Svanberg, Section 1,
equations (1.3)-(1.23).
"""

from __future__ import annotations

import math
import sys
from decimal import MAX_EMAX, MIN_EMIN, ROUND_HALF_EVEN, Context, Decimal, localcontext
from typing import Any

import pandas as pd

from .schema import SingleBaseSingleLRUInput

# Decimal digits the recursion is run in where it cannot start in doubles.
DECIMAL_DIGITS = 50


def _recursion(lam_t: Any, p_0: Any, s_max: int) -> tuple[list, list, list, list]:
    """p, R, EBO and VBO for s = 0..s_max by recursions (1.5), (1.7), (1.11)
    and (1.18), in the arithmetic of its arguments (float or Decimal)."""
    # allocated whole: a size no machine has the address space for fails here,
    # not after hours of filling
    p = [p_0] * (s_max + 1)
    r = [1 - p_0] * (s_max + 1)
    ebo = [lam_t] * (s_max + 1)
    vbo = [lam_t] * (s_max + 1)
    for s in range(s_max):
        p[s + 1] = lam_t * p[s] / (s + 1)
        r[s + 1] = r[s] - p[s + 1]
        ebo[s + 1] = ebo[s] - r[s]
        vbo[s + 1] = vbo[s] - (ebo[s] + ebo[s + 1]) * (1 - r[s])
    return p, r, ebo, vbo


def _starts_in_doubles(lam_t: float) -> bool:
    # below the smallest normal double every p(s) would be 0 or imprecise,
    # leaving shortage_prob at 1 and expected_backorders falling below zero
    return math.exp(-lam_t) >= sys.float_info.min


def _decimal_context() -> Context:
    # every setting given: what is left out is copied from decimal.DefaultContext,
    # which the host application may have changed
    return Context(
        prec=DECIMAL_DIGITS, rounding=ROUND_HALF_EVEN, Emin=MIN_EMIN, Emax=MAX_EMAX, capitals=1, clamp=0, flags=[], traps=[]
    )


def check_computable(params: SingleBaseSingleLRUInput) -> None:
    """`ValueError` if no table can be computed for this input: the
    recursion's starting value is not representable in either arithmetic."""
    lam_t = params.arrival_rate * params.mean_repair_time
    context = _decimal_context()
    if not _starts_in_doubles(lam_t) and not Decimal(-lam_t).exp(context).is_normal(context):
        raise ValueError(
            f"{params.item_name}: arrival_rate * mean_repair_time = {lam_t:g} is beyond "
            "the range of this recursion, which starts from "
            f"exp(-arrival_rate * mean_repair_time), even in {DECIMAL_DIGITS}-digit arithmetic"
        )


def input_warnings(params: SingleBaseSingleLRUInput) -> list[str]:
    """What a reader of this input's table has to be told: the limitations
    that apply to it without stopping the model. `ValueError` for an input
    that does stop it."""
    check_computable(params)
    lam_t = params.arrival_rate * params.mean_repair_time
    if _starts_in_doubles(lam_t):
        return []
    return [
        (
            f"{params.item_name}: arrival_rate * mean_repair_time = {lam_t:g} is more than the "
            "recursion can start from in double precision (about 708); the table is computed "
            f"with the same recursion in {DECIMAL_DIGITS}-digit arithmetic."
        )
    ]


def table_rows(params: SingleBaseSingleLRUInput) -> int:
    """Rows `backorder_table` will have, known without computing it."""
    return params.max_stock_level + 1


def backorder_table(params: SingleBaseSingleLRUInput) -> pd.DataFrame:
    """Backorder/purchase table for stock levels s = 0..max_stock_level.

    Row s is the state after s units are owned; buying the s-th unit is what
    moves the system from row s-1 to row s, so rows s >= 1 double as the
    purchase order (this is the single-item degenerate case of the general
    "which item to buy next" sequence later models will produce).

    The recursion starts from exp(-lambda*T). Where that is not a normal
    double it is run in `DECIMAL_DIGITS`-digit arithmetic instead and the
    results are rounded to doubles (`input_warnings` says so); where it is
    not representable even then, `ValueError` (`check_computable`).
    """
    check_computable(params)
    lam_t = params.arrival_rate * params.mean_repair_time
    s_max = params.max_stock_level

    if _starts_in_doubles(lam_t):
        p, r, ebo, vbo = _recursion(lam_t, math.exp(-lam_t), s_max)
    else:
        with localcontext(_decimal_context()):
            p, r, ebo, vbo = (
                [float(value) for value in column]
                for column in _recursion(Decimal(lam_t), Decimal(-lam_t).exp(), s_max)
            )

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


def basket_for_availability_targets(
    table: pd.DataFrame,
    number_of_systems: int,
    availability_targets: list[float],
) -> pd.DataFrame:
    """Cheapest basket for each of several availability targets (e.g. [0.8,
    0.9, 0.95]), one row per target.

    availability = 1 - EBO(s) / number_of_systems, i.e. the expected fraction
    of the fleet that is mission-capable at a random time. Organizations
    typically think in these terms rather than in absolute EBO, so this is
    the usual entry point for target-driven basket selection.
    """
    if number_of_systems <= 0:
        raise ValueError("number_of_systems must be positive")
    if not availability_targets:
        raise ValueError("provide at least one availability target")

    records = []
    for availability in availability_targets:
        if not 0 < availability < 1:
            raise ValueError(f"availability target {availability!r} must be in (0, 1)")
        target_ebo = (1 - availability) * number_of_systems
        row = basket_for_target(table, target_ebo=target_ebo)
        record = row.to_dict()
        record["availability_target"] = availability
        record["achieved_availability"] = 1 - row["expected_backorders"] / number_of_systems
        record["stock_level"] = int(row.name)
        records.append(record)

    return pd.DataFrame.from_records(records).set_index("availability_target")
