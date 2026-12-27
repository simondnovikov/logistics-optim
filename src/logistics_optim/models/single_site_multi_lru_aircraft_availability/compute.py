"""Model 8 per-item availability tables and the AAM shopping list. An item's
availability is in `slots`, the bounds and the checks in `bounds` and
`checks`.

Equation numbers are O'Malley's, The Aircraft Availability Model (1983).
"""

from __future__ import annotations

import heapq
import itertools
import math
from decimal import Decimal, localcontext
from typing import Any

import pandas as pd

from ...pipeline_start import pay_for_start
from ...precision import decimal_context, rounded_sum
from ..single_site_single_lru.compute import backorder_tables, check_computable
from ..single_site_single_lru.compute import (
    basket_for_availability_targets as _basket_for_availability_targets,
)
from .schema import AircraftAvailabilityInput
from .slots import (
    _arithmetic,
    _as_model_1,
    _from_start,
    check_slots,
    installed_units,
    log_item_availability,
    pipeline_start,
    use_factors,
)

# not used in this module, but can be imported from it (tests/test_compute_names.py)
# isort: off
from ...availability import decimal_expm1, decimal_log1p, log_component_availability  # noqa: F401
from ...checks import Check, out_of_range  # noqa: F401
from ...pipeline_start import ItemStart, PipelineStart, no_start, start_checks, starting_stocks  # noqa: F401
from ...precision import DECIMAL_DIGITS  # noqa: F401
from ..single_site_multi_lru.compute import allocation_steps  # noqa: F401
from ..single_site_single_lru.compute import (  # noqa: F401
    as_work, backorder_table, finite_or_inf, postcheck as _item_postcheck, precompute as _item_precompute,
    tables_work,
)
from ..single_site_single_lru.schema import SingleSiteSingleLRUInput  # noqa: F401
from .bounds import (  # noqa: F401
    APPLICATION_RUN_WORK, APPLICATION_WORK, DECIMAL_LOG_WORK, DECIMAL_TIMES, ITEM_CHECK_WORK, LEVEL_WORK,
    PRODUCT_VARIANT_WORK, RUN_WORK, STEP_WORK, STOCK_WORK, table_rows, work,
)
from .checks import _levels, _never_available, _underflowing_slots, postcheck, precompute  # noqa: F401
from .schema import Item  # noqa: F401
from .slots import (  # noqa: F401
    _decimal_log_mean, _exact_installed, _exact_use_factors, _fits_a_double, _log_mean, _text, beyond_doubles,
    beyond_largest_double, log_availability_rate, runs_in_decimal, starting_backorders,
)
# isort: on


def item_tables(params: AircraftAvailabilityInput, *, raised_precision: bool = False) -> dict[str, pd.DataFrame]:
    """Each item's Model 1 backorder table, the EBO_{i,n} of Chapter 2,
    `Decimal` with `raised_precision`. `ValueError`, before any is
    computed, if one of them cannot be."""
    model_1_inputs = [_as_model_1(item) for item in params.items]
    for item in model_1_inputs:
        check_computable(item, raised_precision=raised_precision)
    tables = backorder_tables(model_1_inputs, raised_precision=raised_precision, decimal_values=raised_precision)
    return {item.item_name: table for item, table in zip(model_1_inputs, tables, strict=True)}


def component_tables(
    params: AircraftAvailabilityInput,
    item_tables: dict[str, pd.DataFrame],
    *,
    factors: dict[tuple[str, str], Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Per item, from its existing quantity up: `expected_backorders` and
    `log_component_availability` (the natural logarithm of the item's
    availability, equation (2.2), from `log_item_availability`) at each
    stock level, and `unit_price`, in the arithmetic of `item_tables`' values
    (`factors`, the use factors, in the same; computed when not given).
    `ValueError` (`check_slots`) before any is computed if one is not a
    probability."""
    first = next(iter(item_tables.values()))
    in_decimal = isinstance(first["expected_backorders"].iloc[0], Decimal)
    installed = installed_units(params, in_decimal=in_decimal)
    factors = use_factors(params, in_decimal=in_decimal) if factors is None else factors
    start = {item.item_name: item.existing_quantity for item in params.items}
    check_slots(
        params,
        {name: table.loc[start[name], "expected_backorders"] for name, table in item_tables.items()},
        installed=installed,
        factors=factors,
    )
    backorders = {
        name: table["expected_backorders"].loc[start[name] :].to_numpy(dtype=object if in_decimal else float)
        for name, table in item_tables.items()
    }
    log_availability = log_item_availability(
        params, backorders, in_decimal=in_decimal, installed=installed, factors=factors
    )
    return {
        name: pd.DataFrame(
            {
                "item": name,
                "expected_backorders": list(backorders[name]),
                "log_component_availability": list(log_availability[name]),
                "unit_price": table["unit_price"].iloc[0],
            },
            index=pd.RangeIndex(start[name], start[name] + len(backorders[name]), name="stock_level"),
        )
        for name, table in item_tables.items()
    }


def convexified_segments(log_availability: list, start: int) -> list[tuple[int, int, Any]]:
    """The units of one item as the shopping list buys them, from stock
    level `start`, whose ln q is `log_availability[0]`: a group of units
    (stock levels from, to) and its gain in ln q. Units are grouped where
    a later unit improves ln q more than an earlier one, as the source's
    Appendix C does, each unit of a group getting the group's geometric
    mean improvement factor: a group is the units between two vertices of
    ln q's upper concave hull. A run of zero availability from `start`
    (ln 0) is one group whose gain is infinite."""
    f = log_availability
    infinite = Decimal("Infinity") if isinstance(f[0], Decimal) else math.inf
    first = 0
    while first < len(f) and f[first] == -infinite:
        first += 1
    if first == len(f):
        return []
    segments = [(start, start + first, infinite)] if first else []
    hull = [first]
    for n in range(first + 1, len(f)):
        # the last vertex goes when the slope into it is below the slope out of it
        while len(hull) >= 2 and (f[hull[-1]] - f[hull[-2]]) * (n - hull[-1]) < (f[n] - f[hull[-1]]) * (
            hull[-1] - hull[-2]
        ):
            hull.pop()
        hull.append(n)
    return segments + [(start + a, start + b, f[b] - f[a]) for a, b in itertools.pairwise(hull)]


def shopping_list(component_tables: dict[str, pd.DataFrame], cost_cap: float) -> pd.DataFrame:
    """The AAM's shopping list (Chapter 3), from per-item tables shaped
    like `component_tables`' (so the same function runs on simulated
    ones).

    One row per purchase (index `step`), in decreasing sort value
    (equation (3.2)): `item_purchased`, `units_purchased` (more than 1 for
    a group, see `convexified_segments`),
    `sort_value`, `cumulative_cost`, `expected_backorders` (all items'),
    `log_availability` (equation (3.3) in logarithms: the sum of
    the items' ln q at the row's stock levels, added up afresh at every row,
    as the expected backorders are, since a running total keeps the
    rounding of its first terms; it is `log_availability_rate` at the row's stock
    levels; `-inf` while an item's q is 0), `availability` (its
    exponential, taken per row), and one `stock_level_<item_name>` column
    per item. The sort values are differences of ln q. Step 0 is the existing
    quantity. A step that takes the cumulative cost to or past `cost_cap` is
    the last; the list also ends when every item reaches its
    `max_stock_level`.

    Computed in the arithmetic of the tables' values (doubles, or `Decimal`
    from `item_tables(raised_precision=True)`); the returned table holds
    doubles either way.
    """
    if cost_cap <= 0:
        raise ValueError("cost_cap must be positive")
    if not component_tables:
        raise ValueError("component_tables must not be empty")
    with localcontext(decimal_context()):
        table = _shopping_list(component_tables, cost_cap)
    for column in ("sort_value", "expected_backorders", "log_availability", "availability"):
        table[column] = table[column].astype(float)
    return table


def _shopping_list(tables: dict[str, pd.DataFrame], cost_cap: float) -> pd.DataFrame:
    names = list(tables)
    in_decimal = isinstance(next(iter(tables.values()))["log_component_availability"].iloc[0], Decimal)
    unit_price = {name: float(table["unit_price"].iloc[0]) for name, table in tables.items()}
    divisor = {name: Decimal(price) if in_decimal else price for name, price in unit_price.items()}
    backorders = {name: dict(table["expected_backorders"].items()) for name, table in tables.items()}
    logs = {name: list(table["log_component_availability"]) for name, table in tables.items()}
    stock = {name: int(table.index[0]) for name, table in tables.items()}
    segments = {name: convexified_segments(logs[name], stock[name]) for name in names}

    # each item's ln q, the terms of the logarithm of equation (2.5)'s product, and its expected
    # backorders at its stock
    current_logs = [logs[name][0] for name in names]
    current_backorders = [backorders[name][stock[name]] for name in names]
    total_cost = 0.0

    def row(step: int, item: str | None, units: int, sort_value: Any) -> dict[str, Any]:
        log = rounded_sum(current_logs)
        return {
            "step": step,
            "item_purchased": item,
            "units_purchased": units,
            "sort_value": sort_value,
            "cumulative_cost": total_cost,
            "expected_backorders": rounded_sum(current_backorders),
            "log_availability": log,
            "availability": log.exp() if in_decimal else math.exp(log),
            **{f"stock_level_{name}": stock[name] for name in names},
        }

    def sort_value(name: str, segment: tuple[int, int, Any]) -> Any:
        low, high, gain = segment
        return gain / ((high - low) * divisor[name])

    rows = [row(0, None, 0, float("nan"))]
    heap = [(-sort_value(name, segments[name][0]), index, 0) for index, name in enumerate(names) if segments[name]]
    heapq.heapify(heap)
    while heap:
        negated, index, position = heapq.heappop(heap)
        name = names[index]
        low, high, _ = segments[name][position]
        stock[name] = high
        total_cost += (high - low) * unit_price[name]
        current_backorders[index] = backorders[name][high]
        current_logs[index] = logs[name][high - tables[name].index[0]]
        rows.append(row(len(rows), name, high - low, -negated))
        if position + 1 < len(segments[name]):
            heapq.heappush(heap, (-sort_value(name, segments[name][position + 1]), index, position + 1))
        if total_cost >= cost_cap:
            break
    return pd.DataFrame(rows).set_index("step")


def analytic_shopping_list(params: AircraftAvailabilityInput, *, raised_precision: bool = False) -> pd.DataFrame:
    """`shopping_list(component_tables(params, item_tables(params)), params.cost_cap)`,
    at raised precision if asked, or if a use factor, the fleet, a product
    variant's aircraft, a quantity_per_system or installed units are beyond the
    range of doubles (`runs_in_decimal`). An item with `start_at_pipeline_mean`
    starts from `pipeline_start`'s stock, which the costs and `cost_cap`
    count."""
    start = pipeline_start(params)
    params = _from_start(params, start)
    in_decimal, _, factors, _ = _arithmetic(params, raised_precision)
    tables = item_tables(params, raised_precision=in_decimal)
    table = shopping_list(component_tables(params, tables, factors=factors), params.cost_cap)
    return pay_for_start(table, start.cost)


def basket_for_availability_targets(table: pd.DataFrame, availability_targets: list[float]) -> pd.DataFrame:
    """Model 1's function of the same name on the shopping list's
    `availability` column, with the output's `stock_level` column renamed
    to `step`. Since the list buys by availability per dollar, the step it
    finds for a target is the cheapest of the list's steps reaching it."""
    baskets = _basket_for_availability_targets(table, availability_targets)
    return baskets.rename(columns={"stock_level": "step"})
