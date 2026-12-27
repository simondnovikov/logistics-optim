"""Model 9: how many rows the shopping list can have and how much work it takes, before it is computed."""

from __future__ import annotations

from ...tails import levels_beyond
from ..depot_multi_site_single_lru.compute import (
    least_backorders,
    most_relative_excess,
    most_variance_excess,
)
from ..single_site_multi_lru.compute import allocation_rows, allocation_steps
from ..single_site_single_lru.compute import (
    DECIMAL_TABLE_ROW_WORK,
    LEVEL_BEYOND_WORK,
    SUMMED_ROW_WORK,
    as_work,
    finite_or_inf,
)
from .pipelines import Params, ProgramHours, _total, pipeline_means, pipeline_start
from .schema import LRUItem
from .tables import _table_key


def table_rows(params: Params, *, raised_precision: bool = False) -> int:
    """The most rows `analytic_shopping_list` can have, known without
    computing it: Model 2's `allocation_rows`, as the list buys one spare per
    step under the same rule for stopping, above the stocks it starts from."""
    levels, budget = _levels_to_buy(params)
    return allocation_rows([item.unit_price for item in params.items], levels, budget)


def _levels_to_buy(params: Params) -> tuple[list[int], float]:
    """How many spares of each item the list can buy, and what `cost_cap`
    leaves for them after the start."""
    start = pipeline_start(params)
    levels = [item.max_stock_level - start.stocks[item.item_name][item.item_name] for item in params.items]
    return levels, params.cost_cap - start.cost


# In the unit of Model 1's `work`, measured on one machine: building a site
# table (its rows are Model 1's), and each candidate split, confidence and logarithm of an item table
SITE_TABLE_WORK = 450.0
SPLIT_WORK = 0.5
CONFIDENCE_WORK = 1.0
# a 50-digit logarithm takes 4 to 80 microseconds, by its argument
DECIMAL_LOG_WORK = 30.0
ITEM_WORK = 2000.0
# each period of the operating program, once: its running total of hours
PERIOD_WORK = 2.0
# a step of the shopping list, and each item's benefit within it per D; where
# any item is in decimal, the step's decimal logarithm and exp, and its decimal
# sums and differences per item and D
STEP_WORK = 60.0
BENEFIT_WORK = 0.02
DECIMAL_STEP_WORK = 60.0
DECIMAL_BENEFIT_WORK = 0.2
RUN_WORK = 2000.0


def _site_pipeline_bounds(params: Params, means: dict[str, float], top: float) -> tuple[float, float]:
    """At most the least mean the site's pipeline can have at any depot
    stock up to `top`, and at least its largest variance-to-mean ratio, 1 +
    (VDBO - DEBO) / (BRpipe + OSpipe + DEBO), bounded as in Model 3."""
    depot = means["depot_repair"]
    least = means["site_repair"] + means["order_and_shipping"] + least_backorders(depot, top)
    if params.approximation == "metric":
        return least, 1.0
    most = most_relative_excess(depot)
    if least > 0:
        most = min(most, most_variance_excess(depot, top) / least)
    return least, 1 + most


def _item_work(params: Params, item: LRUItem, means: dict[str, float], in_decimal: bool) -> float:
    top = as_work(item.max_stock_level)
    systems = as_work(params.number_of_systems)
    reach = systems * as_work(item.quantity_per_system)
    confidences = (top + 1) * (systems + 1)
    rows = (top + 1) * (top + 2) / 2 + (top + 1) * reach
    if in_decimal:
        tables = rows * DECIMAL_TABLE_ROW_WORK
    else:
        least, ratio = _site_pipeline_bounds(params, means, top)
        beyond = levels_beyond(_total(means), ratio, top + reach + 1, least_mean=least)
        # each row's logarithm in `log_at_most` too, at most once more
        tables = 2 * rows * SUMMED_ROW_WORK + (top + 1) * beyond * LEVEL_BEYOND_WORK
    return (
        ITEM_WORK
        + (top + 1) * SITE_TABLE_WORK
        + tables
        + (top + 1) * (top + 2) / 2 * SPLIT_WORK
        + confidences * (CONFIDENCE_WORK + (DECIMAL_LOG_WORK if in_decimal else 0.0))
    )


def work(params: Params, *, raised_precision: bool = False) -> float:
    """An upper bound, up to the constants measured for it, on the
    elementary steps `analytic_shopping_list(params,
    raised_precision=raised_precision)` takes, known without running it.
    Each item (of items that share a table, the first) tabulates a site table for every depot stock 0..s^max, of
    s^max - s_0 + NAC x QPA + 1 rows, tries every split of every total, and
    holds NAC + 1 confidences per total; the operating program's running
    totals of hours are built once, over every period, and each item's
    pipeline means looked up in them; each step of the list forms every
    item's benefit over NAC + 1 values of D (and, at raised
    precision, the logarithms' decimal sums), for at most Model 2's
    `allocation_steps` steps."""
    hours = ProgramHours(params.operating_program)
    distinct = {}
    for item in params.items:
        means = pipeline_means(item, hours, params.evaluation_day)
        distinct.setdefault(_table_key(item, means), (item, means))
    items = sum(_item_work(params, item, means, raised_precision) for item, means in distinct.values())
    items += (len(params.items) - len(distinct)) * ITEM_WORK
    levels, budget = _levels_to_buy(params)
    levels = [as_work(level) for level in levels]
    steps = min(allocation_steps([item.unit_price for item in params.items], levels, budget), sum(levels) + 1)
    benefits = len(params.items) * (as_work(params.number_of_systems) + 1)
    per_step = STEP_WORK + BENEFIT_WORK * benefits
    if raised_precision:
        per_step += DECIMAL_STEP_WORK + DECIMAL_BENEFIT_WORK * benefits
    periods = len(params.operating_program) * PERIOD_WORK
    return finite_or_inf(RUN_WORK + periods + items + steps * per_step)
