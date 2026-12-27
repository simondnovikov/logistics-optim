"""Model 8: how many rows the shopping list can have and how much work it takes, before it is computed.

Equation numbers are O'Malley's, The Aircraft Availability Model (1983).
"""

from __future__ import annotations

import math
from collections import defaultdict

from ..single_site_multi_lru.compute import allocation_steps
from ..single_site_single_lru.compute import as_work, finite_or_inf, tables_work
from .schema import AircraftAvailabilityInput
from .slots import _as_model_1, _from_start, pipeline_start, runs_in_decimal


def table_rows(params: AircraftAvailabilityInput, *, raised_precision: bool = False) -> int:
    """The most rows `analytic_shopping_list` can have, known without
    computing it: step 0 and one row per step, at most one step per unit
    above the stock every item starts from and at most Model 2's
    `allocation_steps` under the cost cap (a step buys one unit or more)."""
    params = _from_start(params, pipeline_start(params))
    levels = [item.max_stock_level - item.existing_quantity for item in params.items]
    steps = allocation_steps(
        [item.unit_price for item in params.items], [as_work(level) for level in levels], params.cost_cap
    )
    return min(sum(levels), math.floor(steps)) + 1 if math.isfinite(steps) else sum(levels) + 1


# The work, in the unit of Model 1's `work`, of each stock level of an item
# from its existing quantity (its ln q and hull), of each product variant it is installed
# on at that level (equation (2.4)), of a step of the list and of each item's
# stock written in it; `Decimal` levels and terms cost DECIMAL_TIMES as much
LEVEL_WORK = 3.0
APPLICATION_WORK = 0.5
DECIMAL_TIMES = 30.0
STEP_WORK = 15.0
STOCK_WORK = 1.0
# and of a run however small, and of each item's Model 1 postcheck (pandas'
# fixed cost, about 1.7 ms measured, whatever the table's size)
RUN_WORK = 1000.0
ITEM_CHECK_WORK = 1000.0
# and of each application, whatever the stock levels: its use factor, its installed units and its
# slots, in precompute, the core and postcheck (about 17 to 42 microseconds an application measured,
# the most for items with hourly demand on a share of their product variants, and about 16 more for
# postcheck's check of the slots)
APPLICATION_RUN_WORK = 30.0
# per product variant, each call's passes over the product variants (sizes, fleet, use factors),
# whether or not an item is on it
PRODUCT_VARIANT_WORK = 3.0
# and, at raised precision, of each product variant at each level: equation (2.4) in
# logarithms, a Decimal ln(1 - x), and on several product variants or a share an
# exponential and a logarithm more (about 10 to 280 microseconds a term
# measured, the most for half the slots empty on a share of the aircraft)
DECIMAL_LOG_WORK = 100.0


def work(params: AircraftAvailabilityInput, *, raised_precision: bool = False) -> float:
    """An upper bound, up to the constants measured for it, on the
    elementary steps `analytic_shopping_list(params,
    raised_precision=raised_precision)` takes, known without running it:
    Model 1's `tables_work` for the items' tables (one per distinct
    pipeline), its levels from the existing
    quantity with their applications, and the steps of the list. It also
    counts the item tables `precompute` (up to the existing quantity) and
    `postcheck` (up to `max_stock_level` at most, and for an item it never
    bought, up to its existing quantity and its `max_stock_level`) compute
    again, each item's Model 1 postcheck, each application's use factor,
    slots and postcheck, and the passes over the product variants, so that it bounds
    the three together. At the precision the run uses
    (`runs_in_decimal`), and from the stock the list starts from."""
    params = _from_start(params, pipeline_start(params))
    applications: dict[str, int] = defaultdict(int)
    for a in params.applications:
        applications[a.item_name] += 1
    raised_precision = runs_in_decimal(params, raised_precision=raised_precision)
    times = DECIMAL_TIMES if raised_precision else 1.0
    tables = 2 * tables_work([_as_model_1(item) for item in params.items], raised_precision=raised_precision)
    tables += 2 * tables_work(
        [_as_model_1(item, item.existing_quantity) for item in params.items], raised_precision=raised_precision
    )
    levels = terms = 0.0
    for item in params.items:
        stock_levels = as_work(item.max_stock_level - item.existing_quantity + 1)
        levels += stock_levels * (LEVEL_WORK + APPLICATION_WORK * applications[item.item_name])
        if applications[item.item_name]:
            terms += stock_levels * applications[item.item_name]
    steps = allocation_steps(
        [item.unit_price for item in params.items],
        [as_work(item.max_stock_level - item.existing_quantity) for item in params.items],
        params.cost_cap,
    )
    checks = (
        ITEM_CHECK_WORK * len(params.items)
        + APPLICATION_RUN_WORK * len(params.applications)
        + PRODUCT_VARIANT_WORK * len(params.product_variants)
    )
    logarithms = DECIMAL_LOG_WORK * terms if raised_precision else 0.0
    return finite_or_inf(
        RUN_WORK
        + checks
        + tables
        + times * levels
        + logarithms
        + steps * (STEP_WORK + STOCK_WORK * len(params.items))
    )
