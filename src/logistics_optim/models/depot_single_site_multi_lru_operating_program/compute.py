"""Model 9: each item's pipelines on the evaluation day under an operating
program that changes from day to day (`pipelines`), the best split of its
spares between the depot and the site (`tables`), and, here, the shopping
list of spares that lowers the expected number of systems down under full
cannibalization. The bounds and the checks are in `bounds` and `checks`.

Reference: Slay et al. (1996), equations (3-1)-(3-31) for the pipelines
and backorders, (4-1)-(4-8) and (4-13) for availability with
cannibalization, (4-19)-(4-20) for the greedy shopping list, and Section
2.2.3 for the depot/site split.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from decimal import Decimal, localcontext
from itertools import pairwise

import numpy as np
import pandas as pd

from ...pipeline_start import pay_for_start
from ...precision import decimal_context
from ..single_site_multi_lru.compute import least_levels
from ..single_site_single_lru.compute import (
    basket_for_availability_targets as _basket_for_availability_targets,
)
from .pipelines import Params, pipeline_start
from .schema import depot_stock_column
from .tables import expected_systems_down, item_tables, log_confidence_columns

# not used in this module, but can be imported from it (tests/test_compute_names.py)
# isort: off
from ...availability import in_range_check  # noqa: F401
from ...checks import Check, out_of_range  # noqa: F401
from ...pipeline_start import ItemStart, PipelineStart, start_checks, starting_stocks  # noqa: F401
from ...precision import DECIMAL_DIGITS, DECIMALS_RESOLVE_UP_TO  # noqa: F401
from ...tails import levels_beyond, log_at_most, negative_binomial_backorder_moments  # noqa: F401
from ..depot_multi_site_single_lru.compute import (  # noqa: F401
    empty_pipeline_table, least_backorders, most_relative_excess, most_variance_excess, negative_binomial_table,
    variance_below_mean,
)
from ..single_site_multi_lru.compute import allocation_rows, allocation_steps  # noqa: F401
from ..single_site_single_lru.compute import (  # noqa: F401
    DECIMAL_TABLE_ROW_WORK, LEVEL_BEYOND_WORK, SUMMED_ROW_WORK, as_work, backorder_table, finite_or_inf,
)
from ..single_site_single_lru.schema import SingleSiteSingleLRUInput  # noqa: F401
from .bounds import (  # noqa: F401
    BENEFIT_WORK, CONFIDENCE_WORK, DECIMAL_BENEFIT_WORK, DECIMAL_LOG_WORK, DECIMAL_STEP_WORK, ITEM_WORK,
    PERIOD_WORK, RUN_WORK, SITE_TABLE_WORK, SPLIT_WORK, STEP_WORK, _item_work, _levels_to_buy,
    _site_pipeline_bounds, table_rows, work,
)
from .checks import (  # noqa: F401
    CHANGE_ERROR, ROUNDING_FALL, _approximation_check, _below_zero_checks, _depot_variance_checks,
    _is_below_zero, _item_checks, _unresolved_steps, postcheck, precompute,
)
from .pipelines import (  # noqa: F401
    _UNIT_BITS, ProgramHours, _check_mean, _in_units, _rounded, _total, check_computable, item_pipeline_means,
    largest_pipeline_mean, operating_hours, pipeline_means, raised_precision_needed,
)
from .schema import DepotSingleSiteMultiLRUOperatingProgramInput, LRUItem, OperatingPeriod  # noqa: F401
from .tables import (  # noqa: F401
    _decimal_rows, _depot_table, _double_rows, _item_table, _log, _site_excess, _site_moments, _site_table,
    _table_key, depot_table, item_table, site_table,
)
# isort: on


def _decimals(log_values: np.ndarray) -> np.ndarray:
    """The logarithms as `Decimal`s: a double converts exactly."""
    return np.array([[Decimal(value) for value in row] for row in log_values], dtype=object).reshape(
        log_values.shape
    )


def _log_gains(log_values: np.ndarray) -> np.ndarray:
    """Each row's change in the logarithms to the next row, as doubles; of
    `Decimal`s, formed in 50-digit decimal and rounded once, so that two
    close logarithms do not lose their common digits to rounding first."""
    if log_values.dtype != object:
        with np.errstate(invalid="ignore"):
            return np.diff(log_values, axis=0)
    gains = np.empty((max(len(log_values) - 1, 0), log_values.shape[1]))
    with localcontext(decimal_context()):
        for row, (before, after) in enumerate(pairwise(_decimals(log_values))):
            gains[row] = [
                float(b - a) if a.is_finite() and b.is_finite() else float(b) - float(a)
                for a, b in zip(before, after)
            ]
    return gains


def _exp(log_value: float | Decimal) -> float:
    """exp as a double, `inf` beyond the largest; of a `Decimal`, taken in
    decimal and rounded once."""
    if isinstance(log_value, Decimal):
        with localcontext(decimal_context()):
            return float(log_value.exp())
    try:
        return math.exp(log_value)
    except OverflowError:
        return math.inf


def shopping_list(
    item_tables: dict[str, pd.DataFrame],
    number_of_systems: int,
    cost_cap: float,
    *,
    least_stocks: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """The greedy ENMCS heuristic (Section 4.2.2): from no spares, or the
    stocks of `least_stocks` by item name, buy one
    spare at a time of the item with the largest B_j / c_j, where B_j =
    sum over D of W_D x (ln Pr(NMCS_j <= D | s_j + 1) - ln Pr(NMCS_j <= D |
    s_j)) (4-19) and W_D = Pr(NMCS <= D) for the spares bought so far
    (4-20), recomputed after every buy. Of equal ratios, the first item.
    Every W_D of a step is divided by the step's largest, Pr(NMCS <= NAC),
    before B_j is formed: dividing them all by one positive number leaves
    the ranking of the items as it is, and keeps the weights representable
    where Pr(NMCS <= D) is below the smallest double at every D.

    Takes per-item tables (`item_table`'s shape: `unit_price`,
    `depot_stock_level`, `expected_backorders` and `log_confidence_0` ..
    `log_confidence_<number_of_systems>`, index the item's total stock,
    in doubles or `Decimal`s), not the schema, so it runs on tables
    computed any other way. Where any table is in `Decimal`s, the
    logarithms (every item's, a double converting exactly) are summed and
    differenced in 50-digit decimal, and each is rounded to a double only
    at the exp that needs its plain value: the weights, ENMCS and
    `marginal_value`. Each item's changes in its logarithms from one spare
    to the next are formed in decimal and rounded once.

    `cumulative_cost` and `cost_cap` count what is bought above
    `least_stocks`. One row per step (index `step`, step 0 buying nothing):
    `item_purchased`, `marginal_value` (its B_j / c_j, formed in
    logarithms, ln |B_j| being the scaled benefit's plus ln Pr(NMCS <=
    NAC), and exponentiated last: 0 only where it is smaller in magnitude
    than the smallest positive double, `inf` where it is beyond the
    largest), `scaled_marginal_value` (its B_j / c_j with the scaled
    weights, what the items are ranked by; 0 or below where no item's B_j
    is positive, `inf` where it is beyond the largest double), `cumulative_cost`,
    `expected_backorders` (the items' sum at their splits),
    `availability` (1 - ENMCS / NAC, 4-2), `expected_systems_down`
    (ENMCS) and, per item, `stock_level_<item>` (its total) and
    `stock_level_<item>_depot` (of which at the depot).

    Stops after the step whose cost reaches `cost_cap`, or when every item
    has reached the last stock level of its table."""
    if cost_cap <= 0:
        raise ValueError("cost_cap must be positive")
    if not item_tables:
        raise ValueError("item_tables must not be empty")
    least = least_levels(least_stocks, item_tables)
    for name, table in item_tables.items():
        if least[name] >= len(table):
            raise ValueError(f"{name}: its least stock, {least[name]}, is above its table's last, {len(table) - 1}")
    # an item's table from its least stock on is that of an item starting there
    item_tables = {name: table.iloc[least[name] :] for name, table in item_tables.items()}
    columns = log_confidence_columns(number_of_systems)
    names = list(item_tables)
    values = [table[columns].to_numpy() for table in item_tables.values()]
    gains = [_log_gains(value) for value in values]
    # where any item is in decimal, the logarithms stay decimal up to each exp: a double
    # item's table stays in doubles, and only its current row is converted (exactly)
    in_decimal = any(value.dtype == object for value in values)
    logs = [value if value.dtype == object else value.astype(float) for value in values]

    def row(log: np.ndarray, level: int) -> np.ndarray:
        return _decimals(log[level : level + 1])[0] if in_decimal else log[level]

    ebos = [table["expected_backorders"].to_numpy(dtype=float) for table in item_tables.values()]
    prices = np.array([float(table["unit_price"].iloc[0]) for table in item_tables.values()])
    tops = np.array([len(table) - 1 for table in item_tables.values()])

    with localcontext(decimal_context()):
        log_prices = [Decimal(price).ln() if in_decimal else math.log(price) for price in prices]
        stock = np.zeros(len(names), dtype=int)
        current = np.array([ebo[0] for ebo in ebos])
        # each item's logarithms at its current stock, summed afresh at every step: a
        # running sum would keep the rounding of its largest terms long after they are gone
        log_rows = np.array([row(log, 0) for log in logs])
        # ln Pr(NMCS <= D) for D = 0..NAC
        log_at_most = log_rows.sum(axis=0)
        log_gains = np.array([gain[0] if len(gain) else np.zeros(len(columns)) for gain in gains])

        bought, marginal_values, scaled_values = [-1], [math.nan], [math.nan]
        total_costs, totals, downs = [0.0], [float(np.sum(current))], [expected_systems_down(log_at_most)]
        total_cost = 0.0
        while True:
            active = np.flatnonzero(stock < tops)
            if not len(active):
                break
            log_largest = log_at_most.max()
            if log_largest > -math.inf:
                weights = np.exp(np.asarray(log_at_most - log_largest, dtype=float))
            else:
                weights = np.zeros(len(columns))
            used = weights > 0
            benefit = log_gains[np.ix_(active, used)] @ weights[used]
            with np.errstate(over="ignore"):
                quotients = benefit / prices[active]
            best = int(np.argmax(quotients))
            choice, scaled_benefit = int(active[best]), float(benefit[best])

            log = logs[choice]
            stock[choice] += 1
            log_rows[choice] = row(log, stock[choice])
            log_at_most = log_rows.sum(axis=0)
            current[choice] = ebos[choice][stock[choice]]
            if stock[choice] < tops[choice]:
                log_gains[choice] = gains[choice][stock[choice]]
            total_cost += prices[choice]

            bought.append(choice)
            scaled_values.append(float(quotients[best]))
            if scaled_benefit:
                log_scaled = Decimal(abs(scaled_benefit)).ln() if in_decimal else math.log(abs(scaled_benefit))
                magnitude = _exp(log_scaled + log_largest - log_prices[choice])
                marginal_values.append(math.copysign(magnitude, scaled_benefit))
            else:
                marginal_values.append(0.0)
            total_costs.append(total_cost)
            totals.append(float(np.sum(current)))
            downs.append(expected_systems_down(log_at_most))
            if total_cost >= cost_cap:
                break

    steps = len(bought)
    increments = np.zeros((steps, len(names)), dtype=int)
    increments[np.arange(1, steps), bought[1:]] = 1
    stock_levels = np.cumsum(increments, axis=0)
    down = np.array(downs)
    table = pd.DataFrame(
        {
            "item_purchased": [None] + [names[i] for i in bought[1:]],
            "marginal_value": marginal_values,
            "scaled_marginal_value": scaled_values,
            "cumulative_cost": total_costs,
            "expected_backorders": totals,
            "availability": 1 - down / number_of_systems,
            "expected_systems_down": down,
        },
        index=pd.RangeIndex(steps, name="step"),
    )
    depot = {name: table_["depot_stock_level"].to_numpy(dtype=int) for name, table_ in item_tables.items()}
    stocks = pd.DataFrame(
        {f"stock_level_{name}": least[name] + stock_levels[:, j] for j, name in enumerate(names)}
        | {depot_stock_column(name): depot[name][stock_levels[:, j]] for j, name in enumerate(names)},
        index=table.index,
    )
    return pd.concat([table, stocks], axis=1)


def analytic_shopping_list(params: Params, *, raised_precision: bool = False) -> pd.DataFrame:
    """`shopping_list(item_tables(params), params.number_of_systems,
    params.cost_cap)`, at raised precision if asked; `ValueError` before
    anything is computed if the input cannot be (`check_computable`). An
    item with `start_at_pipeline_mean` starts from `pipeline_start`'s stock,
    which the costs and `cost_cap` count."""
    tables = item_tables(params, raised_precision=raised_precision)
    start = pipeline_start(params)
    least = {name: start.stocks[name][name] for name in tables}
    table = shopping_list(tables, params.number_of_systems, params.cost_cap - start.cost, least_stocks=least)
    return pay_for_start(table, start.cost)


def basket_for_availability_targets(table: pd.DataFrame, availability_targets: list[float]) -> pd.DataFrame:
    """Model 1's function of the same name on the `availability` column of
    `shopping_list` (1 - ENMCS / NAC under cannibalization), with the
    output's `stock_level` column renamed to `step`: for each target, the
    first (cheapest) step of the list that reaches it, one row per target,
    with `achieved_availability`."""
    return _basket_for_availability_targets(table, availability_targets).rename(columns={"stock_level": "step"})
