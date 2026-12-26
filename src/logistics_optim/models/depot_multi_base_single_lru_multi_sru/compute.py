"""Model 5: the source's three steps for the efficient curve of a depot
holding the workshop, spare LRUs and spare SRUs, and several bases holding
spare LRUs.

Reference: Svanberg, Section 5, equations (5.1)-(5.6) and Steps 1-3.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from decimal import Decimal, localcontext
from functools import cache
from itertools import groupby

import numpy as np
import pandas as pd

from ...availability import (
    Distribution,
    availability_findings,
    decimal_fleet_systems_down_at,
    fleet_systems_at,
    fleet_systems_down_work,
    insert_availability,
    pooled_units_checks,
    share_up_availability,
)
from ...checks import Check, out_of_range
from ...input_paths import PATHS_AGREE_WITHIN
from ...pipeline_start import (
    ItemStart,
    PipelineStart,
    after_start,
    pay_for_start,
    start_checks,
    starting_stocks,
)
from ...precision import (
    check_pipelines_computable,
    decimal_context,
    pipeline_precision_checks,
    rounded_sum,
    rounding_checks,
)
from ...tails import Backorders, grouped_backorders, levels_beyond
from ..depot_multi_base_single_lru.compute import (
    COST_CAP_TOLERANCE,
    FewestBackorders,
    empty_pipeline_columns,
    least_backorders,
    least_base_backorders,
    rows_by_value,
)
from ..depot_multi_base_single_lru.schema import DEPOT
from ..single_base_multi_lru.compute import (
    allocation_steps,
    allocation_work,
    least_levels,
    marginal_allocation,
    sum_over_states,
)
from ..single_base_single_lru.compute import (
    DECIMAL_TABLE_ROW_WORK,
    LEVEL_BEYOND_WORK,
    SUMMED_ROW_WORK,
    TABLE_WORK,
    Columns,
    as_work,
    backorder_columns,
    basket_for_target,  # noqa: F401 - re-exported, generic over table shape
    check_finite_product,
    columns_table,
    finite_or_inf,
    shared_backorder_columns,
)
from ..single_base_single_lru.schema import SingleBaseSingleLRUInput
from ..single_base_single_lru_multi_sru.compute import (
    CURVE_SRU_WORK,
    POINT_SRU_WORK,
    POINT_WORK,
    RUN_WORK,
    basket_for_availability_targets,  # noqa: F401 - re-exported, the same table shape
    efficient_curve,  # noqa: F401 - re-exported, the same table shape
    efficient_points,
    lru_spares_within,
    max_sru_stock,
    sru_levels,
    sru_steps,
    sru_tables,
    step_1_work,
)
from ..single_base_single_lru_multi_sru.compute import (
    table_rows as _workshop_table_rows,
)
from ..single_base_single_lru_multi_sru.schema import SingleBaseSingleLRUMultiSRUInput
from .schema import Base, DepotMultiBaseSingleLRUMultiSRUInput

DEPOT_STOCK = f"stock_level_{DEPOT}"
# table_rows computes Step 2 when Model 4's bound on its points is at most this
STEP_2_ROWS_COMPUTED = 20_000


def lru_demand_rate(params: DepotMultiBaseSingleLRUMultiSRUInput) -> float:
    """lambda_00: the bases' demand rates added up, infinite beyond a double."""
    return rounded_sum([base.demand_rate for base in params.bases])


def depot_time(params: DepotMultiBaseSingleLRUMultiSRUInput) -> float:
    """T_00: transit from a base to the depot, then repair."""
    return params.transit_time_base_to_depot + params.repair_turnaround_time_sru_in_stock


def _least_stocks(params: DepotMultiBaseSingleLRUMultiSRUInput, least_stocks: Mapping[str, int] | None) -> dict[str, int]:
    """The least stock of the LRU at the depot and at each base, and of each SRU, by name."""
    places = [DEPOT, *(base.base_name for base in params.bases), *(sru.sru_name for sru in params.srus)]
    return least_levels(least_stocks, places)


def pipeline_start(
    params: DepotMultiBaseSingleLRUMultiSRUInput, least_stocks: Mapping[str, int] | None = None
) -> PipelineStart:
    """Where the curve starts (`logistics_optim.pipeline_start`), by `depot`,
    base and SRU name, with `least_stocks` already there: the depot's pipeline is
    the units on their way to it or being repaired, with no wait for an SRU,
    and a base's those on their way to it, with no wait at the depot."""
    held = _least_stocks(params, least_stocks)
    time = params.transit_time_depot_to_base
    means = {DEPOT: lru_demand_rate(params) * depot_time(params)}
    means |= {base.base_name: base.demand_rate * time for base in params.bases}
    means |= {sru.sru_name: sru.demand_rate * sru.repair_turnaround_time for sru in params.srus}
    prices = {DEPOT: params.depot_unit_price} | {base.base_name: base.unit_price for base in params.bases}
    prices |= {sru.sru_name: sru.unit_price for sru in params.srus}
    return starting_stocks(
        [ItemStart(params.item_name, on=params.start_at_pipeline_mean, means=means, unit_prices=prices, held=held)],
        params.cost_cap,
    )


def _of_srus(params: DepotMultiBaseSingleLRUMultiSRUInput, least: Mapping[str, int]) -> dict[str, int]:
    return {sru.sru_name: least[sru.sru_name] for sru in params.srus}


def workshop_input(params: DepotMultiBaseSingleLRUMultiSRUInput) -> SingleBaseSingleLRUMultiSRUInput:
    """The depot's workshop as Model 4's input, for Steps 1 and 2: the LRU,
    named like the depot, with its price at the depot c_00 and T_00 as its
    repair time, the SRUs and the cost cap, under METRIC."""
    return SingleBaseSingleLRUMultiSRUInput(
        item_name=DEPOT,
        unit_price=params.depot_unit_price,
        repair_turnaround_time_sru_in_stock=depot_time(params),
        srus=params.srus,
        cost_cap=params.cost_cap,
        approximation="metric",
    )


def table_rows(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> int:
    """The most rows `analytic_efficient_curve` can have, known without
    computing Step 3. It has at most one row per SRU solution and cost, and
    Step 3 gives each of Step 2's efficient solutions a curve of at most
    one row per base spare the rest of the cap pays for at the cheapest
    base. With Model 4's bound on Step 2's points (`workshop_input`) at
    most `STEP_2_ROWS_COMPUTED`, and `work`'s bound on Steps 1 and 2 at
    most `STEPS_1_2_WORK_COMPUTED`, Step 2 is computed and its efficient
    solutions' curves counted; otherwise every point of Step 2 is given a
    curve as long as the whole cap allows, which is far looser. Step 2 is
    computed at the precision the run uses: which of its points are
    efficient can differ within rounding. With one LRU price everywhere a
    cost is a total LRU stock, and Model 4's bound holds too. Every count
    is of what is bought above `least_stocks`, which decide only what Step
    2 is computed to, or above the start of `start_at_pipeline_mean`.
    `ValueError` where Step 2 is computed and `check_computable` refuses."""
    params, least, _ = after_start(params, pipeline_start(params, least_stocks))
    step_2_rows = _workshop_table_rows(workshop_input(params))
    if not _steps_1_2_computed(params, step_2_rows, least, raised_precision=raised_precision):
        bound = step_2_rows * (_most_base_spares(params, params.cost_cap) + 1)
    else:
        bound = sum(
            _most_base_spares(params, budget) + 1
            for budget in _bases_budgets(params, least, raised_precision=raised_precision)
        )
    if _one_lru_price(params):
        return min(step_2_rows, bound)
    return bound


def _bases_budgets(
    params: DepotMultiBaseSingleLRUMultiSRUInput, least: Mapping[str, int], *, raised_precision: bool
) -> list[float]:
    """Steps 1 and 2 computed: for each of Step 2's efficient solutions,
    what the cap leaves for the bases, as `base_curve` takes it."""
    step_2 = depot_solutions(params, raised_precision=raised_precision, least_stocks=least)
    return [_bases_budget(params, solution, least) for solution in step_2[step_2["efficient"]].to_dict("records")]


def _bases_budget(
    params: DepotMultiBaseSingleLRUMultiSRUInput, depot_solution: Mapping, least: Mapping[str, int]
) -> float:
    depot_cost = params.depot_unit_price * (depot_solution[DEPOT_STOCK] - least[DEPOT])
    return params.cost_cap - _sru_cost(params, depot_solution, least) - depot_cost


def _most_base_spares(params: DepotMultiBaseSingleLRUMultiSRUInput, budget: float) -> int:
    return max(base_spares_within(params, budget).values())


# In the unit of Model 1's `work`: the work of one of Step 2's curves (one
# SRU solution's depot table and curve) beyond the table's rows, and of one of
# Step 3's curves beyond its tables, its allocation and its points; each also
# more per base and per SRU column (`CURVE_SRU_WORK`, Model 4's)
DEPOT_CURVE_WORK = 1000.0
CURVE_WORK = 1500.0
CURVE_BASE_WORK = 60.0
# Steps 1 and 2 are computed for a bound only where `steps_1_2_work` is at most
# this too, a few seconds: many SRUs can make Step 1 slow below STEP_2_ROWS_COMPUTED
STEPS_1_2_WORK_COMPUTED = 2e6
# and `work` computes them only where the bound without them is at least this
# many times `steps_1_2_work`: below it, that bound is already near the run
STEPS_1_2_PAY_OFF = 10.0


def _row_work(in_decimal: bool) -> float:
    """The work of a row of a Poisson table, Model 1's."""
    return DECIMAL_TABLE_ROW_WORK if in_decimal else SUMMED_ROW_WORK


def _least_means(
    params: DepotMultiBaseSingleLRUMultiSRUInput, least_stocks: Mapping[str, int] | None = None
) -> dict[str, float]:
    """At most the least mean the depot's and each base's pipeline can have
    at any stocks the cap pays for above `least_stocks`, (5.2) and (5.3)."""
    least = _least_stocks(params, least_stocks)
    workshop = workshop_input(params)
    stocks = max_sru_stock(workshop)
    rate = lru_demand_rate(params)
    srus = sum(
        least_backorders(sru.demand_rate * sru.repair_turnaround_time, as_work(least[sru.sru_name] + stocks[sru.sru_name]))
        for sru in params.srus
    )
    depot = rate * depot_time(params) + srus
    at_the_depot = least_backorders(depot, as_work(least[DEPOT] + lru_spares_within(workshop, 0.0)))
    waiting = params.transit_time_depot_to_base + at_the_depot / rate
    return {DEPOT: depot} | {base.base_name: base.demand_rate * waiting for base in params.bases}


def _depot_table_work(
    params: DepotMultiBaseSingleLRUMultiSRUInput, least: Mapping[str, int], *, in_decimal: bool
) -> float:
    """The work of one of the depot's tables beyond the rows that a cost
    reaches: building it, its rows below the `least` stock,
    and in doubles the stock levels beyond them it reads
    (`logistics_optim.tails.levels_beyond`)."""
    below = as_work(least[DEPOT])
    if in_decimal:
        return TABLE_WORK + below * _row_work(in_decimal)
    rows = params.cost_cap / params.depot_unit_price + 3 + below
    beyond = levels_beyond(pipeline_means(params)[DEPOT], 1.0, rows, least_mean=_least_means(params, least)[DEPOT])
    return TABLE_WORK + beyond * LEVEL_BEYOND_WORK + below * _row_work(in_decimal)


def _base_tables_work(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    least: Mapping[str, int],
    *,
    in_decimal: bool,
    above: float | None = None,
) -> float:
    """The same for every base's tables at one depot stock: of their own rows,
    or of the levels `above` them."""
    held = {base.base_name: as_work(least[base.base_name]) for base in params.bases}
    below = sum(held.values()) * _row_work(in_decimal)
    if in_decimal:
        return TABLE_WORK * len(params.bases) + below
    means, least_means = pipeline_means(params), _least_means(params, least)
    beyond = 0.0
    for base in params.bases:
        name = base.base_name
        rows = params.cost_cap / base.unit_price + 3 + held[name] + (above or 0.0)
        beyond += levels_beyond(means[name], 1.0, rows, least_mean=least_means[name], from_zero=above is None)
    return TABLE_WORK * len(params.bases) + beyond * LEVEL_BEYOND_WORK + below


def steps_1_2_work(
    params: DepotMultiBaseSingleLRUMultiSRUInput, *, in_decimal: bool, least_stocks: Mapping[str, int] | None = None
) -> float:
    """An upper bound on the work of Steps 1 and 2: Model 4's `step_1_work`
    on `workshop_input`, and for each SRU solution, with B of the cap left,
    `DEPOT_CURVE_WORK` and a depot table of at most B / c_00 + 2 rows, each
    a point of Step 2, and the rows below the depot's of `least_stocks`;
    Model 2's `sum_over_states` bounds that sum over the SRU solutions."""
    least = _least_stocks(params, least_stocks)
    row_work = _row_work(in_decimal)
    srus = len(params.srus)
    point = POINT_WORK + POINT_SRU_WORK * (len(params.bases) + srus)
    workshop = workshop_input(params)
    prices, levels = sru_levels(workshop)
    table = _depot_table_work(params, least, in_decimal=in_decimal)
    depot_curve = (
        DEPOT_CURVE_WORK + table + CURVE_SRU_WORK * srus + 2 * (row_work + point),
        (row_work + point) / params.depot_unit_price,
        0.0,
    )
    step_1 = step_1_work(workshop, in_decimal=in_decimal, least_stocks=_of_srus(params, least))
    return step_1 + sum_over_states(prices, levels, params.cost_cap, depot_curve)


def _steps_1_2_computed(
    params: DepotMultiBaseSingleLRUMultiSRUInput, step_2_rows: int, least: Mapping[str, int], *, raised_precision: bool
) -> bool:
    if step_2_rows > STEP_2_ROWS_COMPUTED:
        return False
    return steps_1_2_work(params, in_decimal=raised_precision, least_stocks=least) <= STEPS_1_2_WORK_COMPUTED


def work(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
    started: bool = False,
) -> float:
    """An upper bound, up to the constants measured for it, on the
    elementary steps `analytic_efficient_curve(params,
    raised_precision=raised_precision, least_stocks=least_stocks)` takes,
    known without running Step 3: `steps_1_2_work`, then Step 3. Where
    `table_rows` computes Steps 1 and 2 and the bound without them is
    finite and at least `STEPS_1_2_PAY_OFF` times `steps_1_2_work`, they
    are computed, raising where `table_rows` raises, and each of Step 2's
    efficient solutions, with b left for the bases, gets `base_curve`'s
    tables and Model 2's allocation over them for at most
    `allocation_steps` steps at the cheapest base's price, each a point,
    and the run's `RUN_WORK` (Model 4's) is added; otherwise every point of
    Step 2 is given a curve (`_every_point_work`). From `least_stocks`
    every table also has the rows below them, and so with
    `start_at_pipeline_mean` those below the start. With it, or `started`,
    where `least_stocks` are such a start, the bound without Steps 1 and 2
    has only to be above `steps_1_2_work` for them to be computed: a start
    lowers it more than the run, and the bound is not to grow by it."""
    in_decimal = raised_precision
    start = pipeline_start(params, least_stocks)
    pay_off = 1.0 if started or start.on else STEPS_1_2_PAY_OFF
    params, least, _ = after_start(params, start)
    workshop = workshop_input(params)
    step_1 = step_1_work(workshop, in_decimal=in_decimal, least_stocks=_of_srus(params, least))
    every_point = step_1 + _every_point_work(params, least, in_decimal=in_decimal)
    steps_1_2 = steps_1_2_work(params, in_decimal=in_decimal, least_stocks=least)
    if (
        not math.isfinite(every_point)
        or not every_point >= pay_off * steps_1_2
        or not _steps_1_2_computed(params, _workshop_table_rows(workshop), least, raised_precision=raised_precision)
    ):
        return finite_or_inf(every_point)
    row_work = _row_work(in_decimal)
    bases = len(params.bases)
    columns = bases + len(params.srus)
    point = POINT_WORK + POINT_SRU_WORK * columns
    cheapest = min(base.unit_price for base in params.bases)
    inverse_prices = sum(1 / base.unit_price for base in params.bases)
    allowance = cost_cap_allowance(params)
    tables = _base_tables_work(params, least, in_decimal=in_decimal)
    curve = CURVE_WORK + CURVE_SRU_WORK * columns + bases * (CURVE_BASE_WORK + 2 * row_work) + tables
    curve_again, tables_again, point_again = _availability_terms(params, least, in_decimal=in_decimal)
    curve, point = curve + curve_again, point + point_again
    step_3 = 0.0
    for budget in _bases_budgets(params, least, raised_precision=raised_precision):
        # each base's table holds `base_spares_within` rows past 0 and one more,
        # at most (b + allowance) / c_0j + 2 rows
        rows = tables_again * row_work * max(budget + allowance, 0.0) * inverse_prices
        # every step but the last ends within the budget, at least the cheapest
        # base's price a step: as `allocation_steps` with that base's stock unbounded
        steps = allocation_steps([cheapest], [math.inf], max(budget, cheapest))
        step_3 += curve + rows + allocation_work(steps, bases, in_decimal=in_decimal) + (steps + 1) * point
    # the run's own overhead, Model 4's, which the bound without Steps 1 and 2 leaves out
    return finite_or_inf(RUN_WORK + steps_1_2 + step_3)


def _availability_terms(
    params: DepotMultiBaseSingleLRUMultiSRUInput, least: Mapping[str, int], *, in_decimal: bool
) -> tuple[float, float, float]:
    """`work`'s share for `systems_down`, for each of Step 3's curves: its
    work beyond the rows of the bases' tables computed again (the tables
    twice, at their rows and N levels above them, and N more rows each), how many times the tables' rows are computed (twice
    with `number_of_systems`), and the work of each point
    (`fleet_systems_down_work`). Nothing more without `number_of_systems`."""
    if not params.number_of_systems:
        return 0.0, 1.0, 0.0
    bases = len(params.bases)
    row_work = _row_work(in_decimal)
    tables = _base_tables_work(params, least, in_decimal=in_decimal)
    tables += _base_tables_work(params, least, in_decimal=in_decimal, above=as_work(params.number_of_systems))
    curve = tables + bases * (as_work(params.number_of_systems) + 2) * row_work
    return curve, 2.0, fleet_systems_down_work(bases, params.number_of_systems, in_decimal=in_decimal)


def _every_point_work(
    params: DepotMultiBaseSingleLRUMultiSRUInput, least: Mapping[str, int], *, in_decimal: bool
) -> float:
    """`work` beyond Step 1 with every point of Step 2 given a curve of
    Step 3: with b left after its depot stock, base tables of at most
    (b + `cost_cap_allowance`) / c_0j + 3 rows and Model 2's allocation
    over them for at most b / min c_0j + 3 steps, each a point. Summed
    over a depot table, b falls by c_00 a row, so that sum is quadratic in
    B."""
    row_work = _row_work(in_decimal)
    bases, srus = len(params.bases), len(params.srus)
    columns = bases + srus
    point = POINT_WORK + POINT_SRU_WORK * columns
    base_prices = [base.unit_price for base in params.bases]
    cheapest = min(base_prices)
    curve_again, tables_again, point_again = _availability_terms(params, least, in_decimal=in_decimal)
    point += point_again
    step = allocation_work(1.0, bases, in_decimal=in_decimal) + point
    # one of Step 3's curves at b left: fixed + per_budget * b; a base's table
    # also holds the rows `cost_cap_allowance` adds, at the depot's and SRUs' prices
    fixed = (
        CURVE_WORK
        + CURVE_SRU_WORK * columns
        + bases * (CURVE_BASE_WORK + 3 * row_work)
        + _base_tables_work(params, least, in_decimal=in_decimal)
        + curve_again
        + tables_again * row_work * cost_cap_allowance(params) * sum(1 / price for price in base_prices)
        + 3 * step
    )
    per_budget = tables_again * row_work * sum(1 / price for price in base_prices) + step / cheapest
    # a point of Step 2 with its curve, and the sum over a depot table at B left of
    # (fixed + per_budget * b): at most B / c_00 + 2 rows, and b, falling by c_00 a
    # row while not negative, summed over them at most B^2 / (2 c_00) + B
    depot_cost = params.depot_unit_price
    each = fixed + row_work + point
    table = _depot_table_work(params, least, in_decimal=in_decimal)
    polynomial = (
        DEPOT_CURVE_WORK + table + CURVE_SRU_WORK * srus + 2 * each,
        each / depot_cost + per_budget,
        per_budget / (2 * depot_cost),
    )
    prices, levels = sru_levels(workshop_input(params))
    return sum_over_states(prices, levels, params.cost_cap, polynomial)


def pipeline_means(params: DepotMultiBaseSingleLRUMultiSRUInput) -> dict[str, float]:
    """The largest mean of each pipeline the computation tabulates: the
    LRU's at the depot with no SRU stock (5.2), each SRU's (5.1), and each
    base's with no stock at the depot either (5.3)."""
    lam_00 = lru_demand_rate(params)
    srus = {sru.sru_name: sru.demand_rate * sru.repair_turnaround_time for sru in params.srus}
    depot = lam_00 * depot_time(params) + math.fsum(srus.values())
    bases = {
        base.base_name: base.demand_rate * (params.transit_time_depot_to_base + depot / lam_00)
        for base in params.bases
    }
    return {DEPOT: depot} | srus | bases


def check_computable(params: DepotMultiBaseSingleLRUMultiSRUInput, *, raised_precision: bool = False) -> None:
    """`ValueError` if no table can be computed for this input: some
    pipeline's mean is not a finite double or, with `raised_precision`, is
    beyond what `DECIMAL_DIGITS`-digit arithmetic resolves
    (`check_pipelines_computable`)."""
    check_pipelines_computable(pipeline_means(params), raised_precision=raised_precision)


def raised_precision_needed(params: DepotMultiBaseSingleLRUMultiSRUInput, *, raised_precision: bool = False) -> bool:
    """Whether the computation runs in `DECIMAL_DIGITS`-digit arithmetic:
    only when asked, as in Model 3."""
    return raised_precision


def precompute(
    raw: object, params: DepotMultiBaseSingleLRUMultiSRUInput, *, raised_precision: bool = False
) -> list[Check]:
    """How this input's table will be computed, as a record: the bases' and
    the SRUs' input paths, whether the SRUs' rates add up to the LRU's,
    the prices and the cost cap taken by default, the start at the
    pipelines' means (`start_checks`), the arithmetic and the pipeline
    distributions. `ValueError` if it cannot be computed at all
    (`check_computable`)."""
    check_computable(params, raised_precision=raised_precision)
    start = pipeline_start(params)
    return [
        *_path_checks(raw, params),
        *(pooled_units_checks(params.item_name, raw.items[0].quantity_per_system, params.number_of_systems) if hasattr(raw, "items") else []),
        *_default_checks(raw, params),
        *start_checks(start, params.item_name),
        *_precision_checks(params, raised_precision=raised_precision, started=bool(start.on)),
        approximation_check(),
    ]


def _path_checks(raw: object, params: DepotMultiBaseSingleLRUMultiSRUInput) -> list[Check]:
    lam_00 = lru_demand_rate(params)
    checks = [check for base in getattr(raw, "bases", []) for check in base.path_checks()]
    checks += [check for sru in getattr(raw, "srus", []) for check in sru.path_checks(lam_00)]
    return checks + sru_rate_checks(params)


def sru_rate_checks(params: DepotMultiBaseSingleLRUMultiSRUInput) -> list[Check]:
    """A `warning`, under the LRU's name, when the SRUs' demand rates add
    up to more than `PATHS_AGREE_WITHIN` away from the bases'."""
    lam_00 = lru_demand_rate(params)
    total = math.fsum(sru.demand_rate for sru in params.srus)
    if abs(total - lam_00) <= PATHS_AGREE_WITHIN * lam_00:
        return []
    return [
        Check(
            "precompute",
            params.item_name,
            f"The SRUs' demand rates add up to {total:g} per day, more than {PATHS_AGREE_WITHIN:.0%} away from "
            f"the bases' added up, {lam_00:g}; the model has every removed LRU need exactly one of its SRUs replaced.",
            "The bases' sum is used as the LRU's demand rate at the workshop, and each SRU's own rate for its "
            "pipeline; check the bases' and the SRUs' rates or shares.",
            "warning",
        )
    ]


def _default_checks(raw: object, params: DepotMultiBaseSingleLRUMultiSRUInput) -> list[Check]:
    items = getattr(raw, "items", None)
    if not items:
        return []
    unit_price = items[0].unit_price
    checks = []
    if raw.depot_unit_price is None:
        checks.append(
            Check(
                "precompute",
                DEPOT,
                "No depot_unit_price was given.",
                f"The item's unit_price, {unit_price:,.15g}, is used.",
                "info",
            )
        )
    checks += [
        Check(
            "precompute",
            base.base_name,
            "No unit_price was given for this base.",
            f"The item's unit_price, {unit_price:,.15g}, is used.",
            "info",
        )
        for base in raw.bases
        if base.unit_price is None
    ]
    if raw.cost_cap is None:
        checks.append(
            Check(
                "precompute",
                "all",
                "No cost_cap was given.",
                f"cost_cap is {params.cost_cap:,.15g}: Model 1's default horizon of spare LRUs for the whole fleet's "
                "pipeline with no stock anywhere, each at the dearest price of a spare LRU.",
                "info",
            )
        )
    return checks


def _precision_checks(
    params: DepotMultiBaseSingleLRUMultiSRUInput, *, raised_precision: bool, started: bool
) -> list[Check]:
    return pipeline_precision_checks(
        pipeline_means(params),
        raised_precision=raised_precision,
        computed="The SRUs', the depot's and the bases' recursions and the totals of expected backorders",
        started=started,
    )


def approximation_check() -> Check:
    """The `info` check naming the approximation, METRIC, the only one."""
    return Check(
        "precompute",
        "all",
        "The approximation is metric, the only one the source gives for this model.",
        "The number of LRUs in repair at the depot and every base's pipeline are taken as Poisson (METRIC).",
        "info",
    )


def postcheck(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    table: pd.DataFrame,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> list[Check]:
    """What the computed table shows that its reader has to know: values
    below zero, expected backorders that go up with the base stock on one
    of Step 3's curves (one SRU solution and depot stock) or, with one LRU
    price everywhere, with the total LRU stock on one SRU solution's curve,
    the rows where a pipeline was taken as empty, and an `availability`
    that is not what it has to be (`availability_findings`), with what
    would remove them: a lower cost_cap only without `least_stocks` or a
    start at the pipelines' means, where the table starts whatever the cap."""
    findings = out_of_range(
        table,
        {
            "expected_backorders": (0.0, None),
            "depot_expected_backorders": (0.0, None),
            "sru_expected_backorders": (0.0, None),
        },
    )
    base_stock = table[[f"stock_level_{base.base_name}" for base in params.bases]].sum(axis=1)
    by_curve = table.assign(base_stock=base_stock).sort_values(["sru_step", DEPOT_STOCK, "base_stock"], kind="stable")
    rises = by_curve.groupby(["sru_step", DEPOT_STOCK])["expected_backorders"].diff() > 0
    if rises.any():
        first = by_curve.loc[rises[rises].index[0]]
        findings.append(
            f"expected_backorders goes up with the base stock on one of Step 3's curves in {int(rises.sum())} of "
            f"{len(table)} rows, the first at SRU solution {int(first['sru_step'])}, depot stock "
            f"{int(first[DEPOT_STOCK])} and base stock {int(first['base_stock'])}."
        )
    if _one_lru_price(params):
        # with one price, each row is the least backorders at its SRU solution and total LRU stock
        lru_stock = base_stock + table[DEPOT_STOCK]
        by_stock = table.assign(lru_stock=lru_stock).sort_values(["sru_step", "lru_stock"], kind="stable")
        rises = by_stock.groupby("sru_step")["expected_backorders"].diff() > 0
        if rises.any():
            first = by_stock.loc[rises[rises].index[0]]
            findings.append(
                f"expected_backorders goes up with the LRU stock in {int(rises.sum())} of {len(table)} rows, the "
                f"first at SRU solution {int(first['sru_step'])} and LRU stock {int(first['lru_stock'])}."
            )
    empty_rows = []
    empty = table["depot_distribution"] == "empty"
    if empty.any():
        empty_rows.append(
            f"The LRU's pipeline at the depot has no positive mean in {int(empty.sum())} of {len(table)} rows, the "
            f"first at solution {empty.idxmax()}; with no transit time to the depot and no repair time it was "
            "taken as empty there, although it holds a small positive number of units."
        )
    empty = table["base_distribution"] == "empty"
    if empty.any():
        empty_rows.append(
            f"The bases' pipelines have no positive mean in {int(empty.sum())} of {len(table)} rows, the first at "
            f"solution {empty.idxmax()}; with no transit time from the depot they were taken as empty there, "
            "although they hold a small positive number of units."
        )
    if params.number_of_systems:
        findings += availability_findings(table, params.number_of_systems)
    start = pipeline_start(params, least_stocks)
    held = bool(start.on) or any(start.stocks[params.item_name].values())
    return rounding_checks(findings, table, in_decimal=raised_precision, empty=empty_rows, existing_quantity=held)


# a curve before it is a table: its columns by name, some of them one value for every row
Curve = dict[str, object]


def _columns(curve: Curve) -> Columns:
    """`curve` with every column as long as `cumulative_cost`."""
    rows = len(curve["cumulative_cost"])
    return {
        name: column if isinstance(column, np.ndarray) else np.full(rows, column, dtype=object if isinstance(column, str) else None)
        for name, column in curve.items()
    }


def _stacked(curves: Iterable[Curve]) -> pd.DataFrame:
    """The curves' rows one after another, as one table."""
    return pd.DataFrame(_concatenated(curves))


def _concatenated(curves: Iterable[Curve]) -> Columns:
    columns = [_columns(curve) for curve in curves]
    # each column let go once it is copied, so that the rows are not held twice
    return {name: np.concatenate([own.pop(name) for own in columns]) for name in list(columns[0])}


def _sru_stock(params: DepotMultiBaseSingleLRUMultiSRUInput, row: Mapping) -> dict[str, int]:
    return {f"stock_level_{sru.sru_name}": int(row[f"stock_level_{sru.sru_name}"]) for sru in params.srus}


def _sru_cost(params: DepotMultiBaseSingleLRUMultiSRUInput, row: Mapping, least: Mapping[str, int]) -> float:
    # as Model 4's sru_steps adds it up, so that the LRU spares left over are the same
    return math.fsum(
        sru.unit_price * (int(row[f"stock_level_{sru.sru_name}"]) - least[sru.sru_name]) for sru in params.srus
    )


def sru_solutions(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Step 1: Model 4's efficient SRU solutions for the depot's workshop
    (`workshop_input`), every step whose SRU cost is within `cost_cap`. One
    row per step (index `sru_step`), Model 4's `sru_solutions` columns. From
    the SRUs' `least_stocks` (`analytic_efficient_curve`), as there."""
    check_computable(params, raised_precision=raised_precision)
    steps = _sru_steps(params, _least_stocks(params, least_stocks), raised_precision=raised_precision)
    return steps.astype({"expected_backorders": float, "backorder_variance": float})


def _sru_steps(
    params: DepotMultiBaseSingleLRUMultiSRUInput, least: Mapping[str, int], *, raised_precision: bool
) -> pd.DataFrame:
    workshop, held = workshop_input(params), _of_srus(params, least)
    tables = sru_tables(workshop, raised_precision=raised_precision, least_stocks=held)
    return sru_steps(workshop, tables, least_stocks=held)


def depot_lru_table(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    sru_ebo: float,
    max_stock_level: int,
    *,
    raised_precision: bool = False,
) -> tuple[pd.DataFrame, str]:
    """The LRU's backorder table at the depot for its stock
    0..max_stock_level, given the SRUs' summed EBO_i0, and which
    distribution it was computed from. The number of LRUs in repair is
    Poisson with mean (5.2): Model 1's `backorder_table` with lambda_00 and
    that mean divided by it as the time. Empty (`empty_pipeline_table`)
    where that time is not positive as a double, which only happens with
    no transit time to the depot and no repair time."""
    columns, distribution = _depot_lru_columns(params, sru_ebo, max_stock_level, raised_precision=raised_precision)
    return columns_table(columns, DEPOT, params.depot_unit_price), distribution


def _depot_pipeline_time(params: DepotMultiBaseSingleLRUMultiSRUInput, sru_ebo: float) -> float:
    return depot_time(params) + sru_ebo / lru_demand_rate(params)


def _depot_lru_columns(
    params: DepotMultiBaseSingleLRUMultiSRUInput, sru_ebo: float, max_stock_level: int, *, raised_precision: bool
) -> tuple[Columns, str]:
    """`depot_lru_table`'s computation, on arrays."""
    pipeline_time = _depot_pipeline_time(params, sru_ebo)
    if pipeline_time <= 0:
        return empty_pipeline_columns(0.0, max_stock_level), "empty"
    poisson = SingleBaseSingleLRUInput(
        demand_rate=lru_demand_rate(params),
        repair_turnaround_time=pipeline_time,
        unit_price=params.depot_unit_price,
        max_stock_level=max_stock_level,
        item_name=DEPOT,
    )
    return backorder_columns(poisson, raised_precision=raised_precision), "poisson"


def _poisson_pipeline(name: str, demand_rate: float, pipeline_time: float, stop: int) -> tuple[float, float, int]:
    """A Poisson pipeline, or an empty one where its time is not positive,
    with a table of `stop` rows, as `logistics_optim.tails` takes it."""
    mean = demand_rate * pipeline_time if pipeline_time > 0 else 0.0
    check_finite_product(name, mean)
    return mean, 0.0, stop


def _depot_backorders(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    solutions: Iterable[Mapping],
    least: Mapping[str, int],
    *,
    raised_precision: bool,
) -> Iterator[np.ndarray]:
    """EBO_00 by depot stock for each of Step 1's solutions in turn
    (`depot_lru_table`), from the depot's `least` stock on, as many more as
    the rest of the cap pays for; in doubles many solutions' together
    (`logistics_optim.tails.grouped_backorders`)."""
    workshop, lowest = workshop_input(params), least[DEPOT]
    arguments = (
        (
            float(solution["expected_backorders"]),
            lowest + lru_spares_within(workshop, _sru_cost(params, solution, least)),
        )
        for solution in solutions
    )
    if raised_precision:
        for sru_ebo, top in arguments:
            columns, _ = _depot_lru_columns(params, sru_ebo, top, raised_precision=True)
            yield columns["expected_backorders"][lowest:]
        return
    lam_00 = lru_demand_rate(params)
    pipelines = (
        [_poisson_pipeline(DEPOT, lam_00, _depot_pipeline_time(params, sru_ebo), top + 1)] for sru_ebo, top in arguments
    )
    for (table,) in grouped_backorders(pipelines):
        yield table.ebo[lowest:]


def _depot_curve(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    step: int,
    solution: Mapping,
    depot_ebo: np.ndarray,
    least: Mapping[str, int],
) -> Curve:
    sru_cost = _sru_cost(params, solution, least)
    sru_ebo = float(solution["expected_backorders"])
    bought = np.arange(len(depot_ebo))
    return {
        DEPOT_STOCK: least[DEPOT] + bought,
        **_sru_stock(params, solution),
        "sru_step": step,
        "cumulative_cost": params.depot_unit_price * bought + sru_cost,
        "expected_backorders": lru_demand_rate(params) * params.transit_time_depot_to_base + depot_ebo,
        "depot_expected_backorders": depot_ebo,
        "sru_expected_backorders": sru_ebo,
        "depot_distribution": "poisson" if _depot_pipeline_time(params, sru_ebo) > 0 else "empty",
    }


def depot_curves(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> Iterator[pd.DataFrame]:
    """Step 2's curves: for each SRU solution of Step 1 in turn, one row per
    depot LRU stock s_00 = 0, 1, ... while the total cost is within
    `cost_cap`, with no stock at the bases: the depot's and every SRU's
    stock, `sru_step`, `cumulative_cost`, `expected_backorders` (5.5),
    `depot_expected_backorders` (EBO_00), `sru_expected_backorders` (the
    SRUs' summed EBO_i0) and `depot_distribution` (`depot_lru_table`'s).
    From `least_stocks` (`analytic_efficient_curve`) the depot's stock
    starts at its own; (5.5) stays that of no stock at the bases, whatever
    they hold."""
    least = _least_stocks(params, least_stocks)
    for curve in _depot_curves(params, least, raised_precision=raised_precision):
        yield pd.DataFrame(_columns(curve))


def _depot_curves(
    params: DepotMultiBaseSingleLRUMultiSRUInput, least: Mapping[str, int], *, raised_precision: bool
) -> Iterator[Curve]:
    check_computable(params, raised_precision=raised_precision)
    steps = _sru_steps(params, least, raised_precision=raised_precision)
    solutions = steps.to_dict("records")
    backorders = _depot_backorders(params, solutions, least, raised_precision=raised_precision)
    for step, solution, depot_ebo in zip(steps.index.tolist(), solutions, backorders, strict=True):
        yield _depot_curve(params, step, solution, depot_ebo, least)


def depot_solutions(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Step 2's convex hull: Model 4's `efficient_curve` over `depot_curves`,
    every point with `efficient`, whether it is one of Step 2's efficient
    solutions."""
    least = _least_stocks(params, least_stocks)
    return efficient_points(_stacked(_depot_curves(params, least, raised_precision=raised_precision)))


def cost_cap_allowance(params: DepotMultiBaseSingleLRUMultiSRUInput) -> float:
    """How far over `cost_cap` a solution may cost and still be within it:
    `COST_CAP_TOLERANCE` spares of the cheapest kind at the depot, as Model
    4 allows on `workshop_input`."""
    return COST_CAP_TOLERANCE * min(params.depot_unit_price, *(sru.unit_price for sru in params.srus))


def base_spares_within(params: DepotMultiBaseSingleLRUMultiSRUInput, budget: float) -> dict[str, int]:
    """For each base, the most spare LRUs there alone that `budget` pays
    for, with `cost_cap_allowance`; none when it pays for none."""
    allowance = cost_cap_allowance(params)
    return {base.base_name: max(math.floor((budget + allowance) / base.unit_price), 0) for base in params.bases}


def lru_cost(params: DepotMultiBaseSingleLRUMultiSRUInput, depot_stock: int, base_stock: pd.DataFrame) -> np.ndarray:
    """c_00 s_00 + sum_j c_0j s_0j for each row of `base_stock` (one
    `stock_level_<base_name>` column per base), the spares at each price
    counted first, so that two stocks with as many spares at every price
    cost exactly the same."""
    columns = [f"stock_level_{base.base_name}" for base in params.bases]
    return _lru_cost(params, depot_stock, base_stock[columns].to_numpy())


def _lru_cost(params: DepotMultiBaseSingleLRUMultiSRUInput, depot_stock: int, base_stock: np.ndarray) -> np.ndarray:
    """`lru_cost` with a column of `base_stock` per base, in their order."""
    counts: dict[float, np.ndarray] = {params.depot_unit_price: np.full(len(base_stock), depot_stock)}
    for j, base in enumerate(params.bases):
        counts[base.unit_price] = counts.get(base.unit_price, 0) + base_stock[:, j]
    return sum(price * count for price, count in sorted(counts.items()))


def base_tables(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    depot_ebo: float,
    max_stock_levels: dict[str, int],
    *,
    raised_precision: bool = False,
) -> dict[str, pd.DataFrame]:
    """Each base's backorder table for its stock 0..max_stock_levels[name],
    with its price c_0j, given the depot's EBO_00: its pipeline is Poisson
    with mean (5.3), Model 1's `backorder_table` with lambda_0j and T_db +
    EBO_00 / lambda_00 as the time. Empty (`empty_pipeline_table`) where
    that time is not positive as a double, which only happens with no
    transit time from the depot. Bases with the same demand rate and
    stock levels share one computation, as in Model 1's
    `backorder_tables`. At raised
    precision the tables hold `Decimal` values."""
    columns = _base_columns(params, depot_ebo, max_stock_levels, raised_precision=raised_precision)
    return {
        base.base_name: columns_table(columns[base.base_name], base.base_name, base.unit_price) for base in params.bases
    }


def _base_columns(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    depot_ebo: float,
    max_stock_levels: dict[str, int],
    *,
    raised_precision: bool,
) -> dict[str, Columns]:
    """`base_tables`' computation: each base's columns as arrays, the same
    ones for bases with the same pipeline and stock levels."""
    pipeline_time = params.transit_time_depot_to_base + depot_ebo / lru_demand_rate(params)
    if pipeline_time <= 0:
        zero = Decimal(0) if raised_precision else 0.0
        return {base.base_name: empty_pipeline_columns(zero, max_stock_levels[base.base_name]) for base in params.bases}
    inputs = [
        SingleBaseSingleLRUInput(
            demand_rate=base.demand_rate,
            repair_turnaround_time=pipeline_time,
            unit_price=base.unit_price,
            max_stock_level=max_stock_levels[base.base_name],
            item_name=base.base_name,
        )
        for base in params.bases
    ]
    columns = shared_backorder_columns(inputs, raised_precision=raised_precision, decimal_values=raised_precision)
    return {base.base_name: own for base, own in zip(params.bases, columns, strict=True)}


def _base_backorders(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    solutions: Iterable[Mapping],
    least: Mapping[str, int],
    *,
    raised_precision: bool,
) -> Iterator[list[Backorders]]:
    """For each of Step 2's solutions in turn, R and EBO of each base's
    table (`base_tables`), in the bases' order, from the base's `least`
    stock on, one row past what the budget pays for at each base, so that
    the step crossing it can be taken; in doubles many solutions' tables
    together (`logistics_optim.tails.grouped_backorders`)."""
    arguments = (
        (
            float(solution["depot_expected_backorders"]),
            {
                name: least[name] + level + 1
                for name, level in base_spares_within(params, _bases_budget(params, solution, least)).items()
            },
        )
        for solution in solutions
    )
    starts = [least[base.base_name] for base in params.bases]
    if raised_precision:
        for depot_ebo, levels in arguments:
            columns = _base_columns(params, depot_ebo, levels, raised_precision=True)
            yield [
                Backorders(own["backorder_prob"][start:], own["expected_backorders"][start:])
                for own, start in zip(columns.values(), starts, strict=True)
            ]
        return
    lam_00 = lru_demand_rate(params)
    # bases with the same demand rate, price and least stock have the same pipeline and stock levels
    keys = [(base.demand_rate, base.unit_price, start) for base, start in zip(params.bases, starts, strict=True)]
    distinct = dict(zip(keys, params.bases, strict=True))
    places = {key: place for place, key in enumerate(distinct)}
    order = [places[key] for key in keys]
    pipelines = (
        [
            _poisson_pipeline(
                base.base_name,
                base.demand_rate,
                params.transit_time_depot_to_base + depot_ebo / lam_00,
                levels[base.base_name] + 1,
            )
            for base in distinct.values()
        ]
        for depot_ebo, levels in arguments
    )
    for tables in grouped_backorders(pipelines):
        yield [
            Backorders(tables[place].r[start:], tables[place].ebo[start:])
            for place, start in zip(order, starts, strict=True)
        ]


def base_distribution(
    params: DepotMultiBaseSingleLRUMultiSRUInput, base: Base, depot_ebo: float, number: type = float
) -> Distribution:
    """The base's pipeline in `base_tables` as its mean and
    excess, 0 for a Poisson pipeline, in `number`s (`float` or `Decimal`), as
    `logistics_optim.availability` takes it: a mean of 0 where the
    pipeline is empty."""
    pipeline_time = params.transit_time_depot_to_base + depot_ebo / lru_demand_rate(params)
    return number(base.demand_rate * max(pipeline_time, 0.0)), number(0)


def base_curve(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    depot_solution: pd.Series,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Step 3 for one of Step 2's solutions (a row of `depot_solutions`):
    Model 2's `efficient_solutions` over `base_tables`, each base at its own
    price, for k = 0, 1, ... base spares while the total cost is within
    `cost_cap`; the step that crosses it ends the source's sequence and is
    dropped, as in Step 1. One row per k: the depot's, every base's and
    every SRU's stock, `sru_step`, `cumulative_cost` (`lru_cost` and the
    SRUs'), `expected_backorders` (5.6), the solution's
    `depot_expected_backorders`, `sru_expected_backorders` and
    `depot_distribution`, and `base_distribution` (`poisson` or `empty`).
    From `least_stocks`, those `depot_solutions` was given, k = 0 has them at
    the bases."""
    least = _least_stocks(params, least_stocks)
    (tables,) = _base_backorders(params, [depot_solution], least, raised_precision=raised_precision)
    return pd.DataFrame(_columns(_base_curve(params, depot_solution, tables, least)))


def _base_curve(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    depot_solution: Mapping,
    tables: list[Backorders],
    least: Mapping[str, int],
) -> Curve:
    """`base_curve`'s computation, on arrays, given the bases' R and EBO
    from their `least` stocks on (`_base_backorders`)."""
    depot_stock = int(depot_solution[DEPOT_STOCK])
    budget = _bases_budget(params, depot_solution, least)
    depot_ebo = float(depot_solution["depot_expected_backorders"])
    prices = [base.unit_price for base in params.bases]
    allocation = marginal_allocation(
        prices,
        [table.r for table in tables],
        [table.ebo for table in tables],
        max(budget, min(prices)),
    )
    lru_cost_above = _lru_cost(params, depot_stock - least[DEPOT], allocation.stock)
    cost = lru_cost_above + _sru_cost(params, depot_solution, least)
    within = cost <= params.cost_cap + cost_cap_allowance(params)
    stock = allocation.stock[within]
    empty = params.transit_time_depot_to_base + depot_ebo / lru_demand_rate(params) <= 0
    return {
        DEPOT_STOCK: depot_stock,
        **{f"stock_level_{base.base_name}": least[base.base_name] + stock[:, j] for j, base in enumerate(params.bases)},
        **_sru_stock(params, depot_solution),
        "sru_step": int(depot_solution["sru_step"]),
        "cumulative_cost": cost[within],
        "expected_backorders": allocation.expected_backorders[within],
        "depot_expected_backorders": depot_ebo,
        "sru_expected_backorders": float(depot_solution["sru_expected_backorders"]),
        "depot_distribution": depot_solution["depot_distribution"],
        "base_distribution": "empty" if empty else "poisson",
    }


def _least_at_each_cost(curves: Iterable[Curve]) -> Columns:
    """At each cost, the row with the least expected backorders; of equal
    ones, the one given first."""
    rows = _concatenated(curves)
    order = np.lexsort((rows["expected_backorders"], rows["cumulative_cost"]))
    cost = rows["cumulative_cost"][order]
    kept = order[np.concatenate([[True], cost[1:] != cost[:-1]])]
    return {name: column[kept] for name, column in rows.items()}


def restricted_curves(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> Iterator[pd.DataFrame]:
    """Step 3's curves, gathered by SRU solution: for each SRU solution that
    one of Step 2's efficient solutions has, in turn, the `base_curve`s of
    those solutions, keeping at each cost the row with the least expected
    backorders (of equal ones, the one with the least depot stock). A point
    left out has the same cost as one kept and no fewer expected
    backorders, so the convex hull of all of Step 3's points is that of
    these. With one LRU price everywhere, a cost is a total LRU stock."""
    least = _least_stocks(params, least_stocks)
    for curve in _restricted_curves(params, least, raised_precision=raised_precision):
        yield pd.DataFrame(curve)


def _restricted_curves(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    least: Mapping[str, int],
    *,
    raised_precision: bool,
    all_of_them: bool = True,
) -> Iterator[Columns]:
    """`restricted_curves`' computation, or without `all_of_them` in doubles
    without the depot stocks that can have no row in it (`_base_curves`)."""
    check_computable(params, raised_precision=raised_precision)
    step_2 = depot_solutions(params, raised_precision=raised_precision, least_stocks=least)
    efficient = step_2[step_2["efficient"]].sort_values(["sru_step", DEPOT_STOCK]).to_dict("records")
    tables = _base_backorders(params, efficient, least, raised_precision=raised_precision)
    at_least = None
    if not (all_of_them or raised_precision) and _one_lru_price(params):
        at_least = cache(lambda: _least_backorders(params, efficient, least))
    for _, solutions in groupby(zip(efficient, tables, strict=True), key=lambda pair: pair[0]["sru_step"]):
        yield _least_at_each_cost(_base_curves(params, solutions, least, at_least))


def _one_lru_price(params: DepotMultiBaseSingleLRUMultiSRUInput) -> bool:
    return len({params.depot_unit_price, *(base.unit_price for base in params.bases)}) == 1


def _least_backorders(
    params: DepotMultiBaseSingleLRUMultiSRUInput, efficient: list[dict], least: Mapping[str, int]
) -> np.ndarray:
    """Model 3's `least_base_backorders` of every one of Step 3's curves,
    with 0, 1, ... spares above the bases' `least` stocks: no base waits less
    for the depot than with the fewest backorders there of Step 2's
    `efficient` solutions."""
    fewest = min(solution["depot_expected_backorders"] for solution in efficient)
    return least_base_backorders(
        [base.demand_rate for base in params.bases],
        params.transit_time_depot_to_base + fewest / lru_demand_rate(params),
        [least[base.base_name] for base in params.bases],
        # one more than `base_spares_within` counts, whose rounding is not that of a curve's costs
        _most_base_spares(params, params.cost_cap) + 1,
        max(pipeline_means(params).values()),
    )


def _base_curves(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    solutions: Iterable[tuple[dict, list[Backorders]]],
    least: Mapping[str, int],
    at_least: Callable[[], np.ndarray] | None,
) -> Iterator[Curve]:
    """The `_base_curve`s of one SRU solution's depot stocks, in turn. Given
    `at_least` (`_least_backorders`), which needs one LRU price everywhere,
    so that each LRU stock has one cost, only up to the depot stock from
    which none can have a row that `_least_at_each_cost` keeps."""
    fewest, fewer = None, True
    for solution, own in solutions:
        depot_stock = solution[DEPOT_STOCK]
        if at_least is not None and fewest is None:
            # a place for every LRU stock whose cost is within the cap, as `_base_curve` has it
            cap = params.cost_cap + cost_cap_allowance(params)
            stocks = depot_stock - least[DEPOT] + np.arange(math.floor(cap / params.depot_unit_price) + 2)
            costs = params.depot_unit_price * stocks + _sru_cost(params, solution, least)
            fewest = FewestBackorders(range(depot_stock, depot_stock + np.count_nonzero(costs <= cap)))
        # while a curve has fewer backorders somewhere, the next one most likely has too
        elif not fewer and fewest.settled(depot_stock, at_least()):
            return
        curve = _base_curve(params, solution, own, least)
        yield curve
        if fewest is not None:
            fewer = fewest.add(depot_stock, curve["expected_backorders"])


def analytic_efficient_curve(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Step 3's convex hull: Model 4's `efficient_curve(restricted_curves(params))`,
    computed on arrays, in doubles without the curves of Step 3 that can give
    no row of it, at raised precision if asked, with `availability` when
    `number_of_systems` is given: the expected share of the whole fleet that
    is up (`systems_down`); `ValueError` before anything is computed if the
    input cannot be (`check_computable`). With `least_stocks`, by `depot`,
    base and SRU name, the curve starts there at a cost of 0 and holds no
    less anywhere: its costs and `cost_cap` count the spares bought above
    them. With `start_at_pipeline_mean` it starts from `pipeline_start`'s
    stocks, which its costs and `cost_cap` count too."""
    check_computable(params, raised_precision=raised_precision)
    params, least, start_cost = after_start(params, pipeline_start(params, least_stocks))
    curves = _restricted_curves(params, least, raised_precision=raised_precision, all_of_them=False)
    table = efficient_points(_stacked(curves))
    if params.number_of_systems is not None:
        table = insert_availability(table, _fleet(params, table, raised_precision=raised_precision)["availability"])
    return pay_for_start(table, start_cost)


def systems_down(
    params: DepotMultiBaseSingleLRUMultiSRUInput, table: pd.DataFrame, *, raised_precision: bool = False
) -> pd.Series:
    """E[min(B, N)] at each row of a Step 3 `table`, B the bases'
    backorders added up (5.6) and N = `number_of_systems`, the whole fleet:
    each base's backorders from its Poisson pipeline given the row's
    EBO_00 (`base_distribution`), the bases taken as independent
    (`fleet_systems`; at raised precision `decimal_fleet_systems_down`, from
    `base_tables` up to the row's largest stock at that base): this
    package's assumption, as METRIC gives no joint distribution of the
    bases; for two positively quadrant dependent bases it understates the
    share up against the same marginals joined as they are. In the
    arithmetic of the run (`Decimal`s at raised precision)."""
    return _fleet(params, table, raised_precision=raised_precision)["systems_down"]


def _fleet(
    params: DepotMultiBaseSingleLRUMultiSRUInput, table: pd.DataFrame, *, raised_precision: bool
) -> pd.DataFrame:
    """`systems_down` and the `availability` it gives, at each row of `table`."""
    fleet = params.number_of_systems
    names = [base.base_name for base in params.bases]
    base_stocks = table[[f"stock_level_{name}" for name in names]].to_numpy(dtype=int)
    number = Decimal if raised_precision else float
    down, up = np.empty(len(table), dtype=object if raised_precision else float), np.empty(len(table))
    for depot_ebo, rows in rows_by_value(table["depot_expected_backorders"].to_numpy(dtype=float)):
        levels = base_stocks[rows]
        distributions = {base.base_name: base_distribution(params, base, depot_ebo, number) for base in params.bases}
        if raised_precision:
            tops = dict(zip(names, levels.max(axis=0).tolist(), strict=True))
            columns = _base_columns(params, depot_ebo, tops, raised_precision=True)
            with localcontext(decimal_context()):
                down[rows] = decimal_fleet_systems_down_at(columns, levels, fleet, distributions)
        else:
            down[rows], up[rows] = fleet_systems_at(list(distributions.values()), levels, fleet)
    if raised_precision:
        with localcontext(decimal_context()):
            up = share_up_availability(pd.Series(down), fleet).astype(float).to_numpy()
    # a plain index, also where the table's is a range
    index = pd.Index(table.index.to_numpy(), name=table.index.name)
    return pd.DataFrame({"systems_down": down, "availability": up}, index=index)
