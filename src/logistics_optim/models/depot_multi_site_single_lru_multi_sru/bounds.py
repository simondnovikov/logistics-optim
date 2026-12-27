"""Model 5: how many rows the efficient curve can have and how much work it takes, before Step 3 is computed.

Reference: Svanberg, Section 5.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from ...availability import fleet_systems_down_work
from ...pipeline_start import after_start
from ...tails import levels_beyond
from ..depot_multi_site_single_lru.compute import least_backorders
from ..depot_multi_site_single_lru.schema import DEPOT
from ..single_site_multi_lru.compute import (
    allocation_steps,
    allocation_work,
    sum_over_states,
)
from ..single_site_single_lru.compute import (
    DECIMAL_TABLE_ROW_WORK,
    LEVEL_BEYOND_WORK,
    SUMMED_ROW_WORK,
    TABLE_WORK,
    as_work,
    finite_or_inf,
)
from ..single_site_single_lru_multi_sru.compute import (
    CURVE_SRU_WORK,
    POINT_SRU_WORK,
    POINT_WORK,
    RUN_WORK,
    lru_spares_within,
    max_sru_stock,
    sru_levels,
    step_1_work,
)
from ..single_site_single_lru_multi_sru.compute import (
    table_rows as _workshop_table_rows,
)
from .depot import depot_solutions
from .pipelines import (
    _least_stocks,
    _most_site_spares,
    _of_srus,
    _one_lru_price,
    _sites_budget,
    cost_cap_allowance,
    depot_time,
    lru_demand_rate,
    pipeline_means,
    pipeline_start,
    workshop_input,
)
from .schema import DepotMultiSiteSingleLRUMultiSRUInput

# table_rows computes Step 2 when Model 4's bound on its points is at most this
STEP_2_ROWS_COMPUTED = 20_000


def table_rows(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> int:
    """The most rows `analytic_efficient_curve` can have, known without
    computing Step 3. It has at most one row per SRU solution and cost, and
    Step 3 gives each of Step 2's efficient solutions a curve of at most
    one row per site spare the rest of the cap pays for at the cheapest
    site. With Model 4's bound on Step 2's points (`workshop_input`) at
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
        bound = step_2_rows * (_most_site_spares(params, params.cost_cap) + 1)
    else:
        bound = sum(
            _most_site_spares(params, budget) + 1
            for budget in _sites_budgets(params, least, raised_precision=raised_precision)
        )
    if _one_lru_price(params):
        return min(step_2_rows, bound)
    return bound


def _sites_budgets(
    params: DepotMultiSiteSingleLRUMultiSRUInput, least: Mapping[str, int], *, raised_precision: bool
) -> list[float]:
    """Steps 1 and 2 computed: for each of Step 2's efficient solutions,
    what the cap leaves for the sites, as `site_curve` takes it."""
    step_2 = depot_solutions(params, raised_precision=raised_precision, least_stocks=least)
    return [_sites_budget(params, solution, least) for solution in step_2[step_2["efficient"]].to_dict("records")]


# In the unit of Model 1's `work`: the work of one of Step 2's curves (one
# SRU solution's depot table and curve) beyond the table's rows, and of one of
# Step 3's curves beyond its tables, its allocation and its points; each also
# more per site and per SRU column (`CURVE_SRU_WORK`, Model 4's)
DEPOT_CURVE_WORK = 1000.0
CURVE_WORK = 1500.0
CURVE_SITE_WORK = 60.0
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
    params: DepotMultiSiteSingleLRUMultiSRUInput, least_stocks: Mapping[str, int] | None = None
) -> dict[str, float]:
    """At most the least mean the depot's and each site's pipeline can have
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
    waiting = params.transit_time_depot_to_site + at_the_depot / rate
    return {DEPOT: depot} | {site.site_name: site.demand_rate * waiting for site in params.sites}


def _depot_table_work(
    params: DepotMultiSiteSingleLRUMultiSRUInput, least: Mapping[str, int], *, in_decimal: bool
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


def _site_tables_work(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
    least: Mapping[str, int],
    *,
    in_decimal: bool,
    above: float | None = None,
) -> float:
    """The same for every site's tables at one depot stock: of their own rows,
    or of the levels `above` them."""
    held = {site.site_name: as_work(least[site.site_name]) for site in params.sites}
    below = sum(held.values()) * _row_work(in_decimal)
    if in_decimal:
        return TABLE_WORK * len(params.sites) + below
    means, least_means = pipeline_means(params), _least_means(params, least)
    beyond = 0.0
    for site in params.sites:
        name = site.site_name
        rows = params.cost_cap / site.unit_price + 3 + held[name] + (above or 0.0)
        beyond += levels_beyond(means[name], 1.0, rows, least_mean=least_means[name], from_zero=above is None)
    return TABLE_WORK * len(params.sites) + beyond * LEVEL_BEYOND_WORK + below


def steps_1_2_work(
    params: DepotMultiSiteSingleLRUMultiSRUInput, *, in_decimal: bool, least_stocks: Mapping[str, int] | None = None
) -> float:
    """An upper bound on the work of Steps 1 and 2: Model 4's `step_1_work`
    on `workshop_input`, and for each SRU solution, with B of the cap left,
    `DEPOT_CURVE_WORK` and a depot table of at most B / c_00 + 2 rows, each
    a point of Step 2, and the rows below the depot's of `least_stocks`;
    Model 2's `sum_over_states` bounds that sum over the SRU solutions."""
    least = _least_stocks(params, least_stocks)
    row_work = _row_work(in_decimal)
    srus = len(params.srus)
    point = POINT_WORK + POINT_SRU_WORK * (len(params.sites) + srus)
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
    params: DepotMultiSiteSingleLRUMultiSRUInput, step_2_rows: int, least: Mapping[str, int], *, raised_precision: bool
) -> bool:
    if step_2_rows > STEP_2_ROWS_COMPUTED:
        return False
    return steps_1_2_work(params, in_decimal=raised_precision, least_stocks=least) <= STEPS_1_2_WORK_COMPUTED


def work(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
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
    efficient solutions, with b left for the sites, gets `site_curve`'s
    tables and Model 2's allocation over them for at most
    `allocation_steps` steps at the cheapest site's price, each a point,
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
    sites = len(params.sites)
    columns = sites + len(params.srus)
    point = POINT_WORK + POINT_SRU_WORK * columns
    cheapest = min(site.unit_price for site in params.sites)
    inverse_prices = sum(1 / site.unit_price for site in params.sites)
    allowance = cost_cap_allowance(params)
    tables = _site_tables_work(params, least, in_decimal=in_decimal)
    curve = CURVE_WORK + CURVE_SRU_WORK * columns + sites * (CURVE_SITE_WORK + 2 * row_work) + tables
    curve_again, tables_again, point_again = _availability_terms(params, least, in_decimal=in_decimal)
    curve, point = curve + curve_again, point + point_again
    step_3 = 0.0
    for budget in _sites_budgets(params, least, raised_precision=raised_precision):
        # each site's table holds `site_spares_within` rows past 0 and one more,
        # at most (b + allowance) / c_0j + 2 rows
        rows = tables_again * row_work * max(budget + allowance, 0.0) * inverse_prices
        # every step but the last ends within the budget, at least the cheapest
        # site's price a step: as `allocation_steps` with that site's stock unbounded
        steps = allocation_steps([cheapest], [math.inf], max(budget, cheapest))
        step_3 += curve + rows + allocation_work(steps, sites, in_decimal=in_decimal) + (steps + 1) * point
    # the run's own overhead, Model 4's, which the bound without Steps 1 and 2 leaves out
    return finite_or_inf(RUN_WORK + steps_1_2 + step_3)


def _availability_terms(
    params: DepotMultiSiteSingleLRUMultiSRUInput, least: Mapping[str, int], *, in_decimal: bool
) -> tuple[float, float, float]:
    """`work`'s share for `systems_down`, for each of Step 3's curves: its
    work beyond the rows of the sites' tables computed again (the tables
    twice, at their rows and N levels above them, and N more rows each), how many times the tables' rows are computed (twice
    with `number_of_systems`), and the work of each point
    (`fleet_systems_down_work`). Nothing more without `number_of_systems`."""
    if not params.number_of_systems:
        return 0.0, 1.0, 0.0
    sites = len(params.sites)
    row_work = _row_work(in_decimal)
    tables = _site_tables_work(params, least, in_decimal=in_decimal)
    tables += _site_tables_work(params, least, in_decimal=in_decimal, above=as_work(params.number_of_systems))
    curve = tables + sites * (as_work(params.number_of_systems) + 2) * row_work
    return curve, 2.0, fleet_systems_down_work(sites, params.number_of_systems, in_decimal=in_decimal)


def _every_point_work(
    params: DepotMultiSiteSingleLRUMultiSRUInput, least: Mapping[str, int], *, in_decimal: bool
) -> float:
    """`work` beyond Step 1 with every point of Step 2 given a curve of
    Step 3: with b left after its depot stock, site tables of at most
    (b + `cost_cap_allowance`) / c_0j + 3 rows and Model 2's allocation
    over them for at most b / min c_0j + 3 steps, each a point. Summed
    over a depot table, b falls by c_00 a row, so that sum is quadratic in
    B."""
    row_work = _row_work(in_decimal)
    sites, srus = len(params.sites), len(params.srus)
    columns = sites + srus
    point = POINT_WORK + POINT_SRU_WORK * columns
    site_prices = [site.unit_price for site in params.sites]
    cheapest = min(site_prices)
    curve_again, tables_again, point_again = _availability_terms(params, least, in_decimal=in_decimal)
    point += point_again
    step = allocation_work(1.0, sites, in_decimal=in_decimal) + point
    # one of Step 3's curves at b left: fixed + per_budget * b; a site's table
    # also holds the rows `cost_cap_allowance` adds, at the depot's and SRUs' prices
    fixed = (
        CURVE_WORK
        + CURVE_SRU_WORK * columns
        + sites * (CURVE_SITE_WORK + 3 * row_work)
        + _site_tables_work(params, least, in_decimal=in_decimal)
        + curve_again
        + tables_again * row_work * cost_cap_allowance(params) * sum(1 / price for price in site_prices)
        + 3 * step
    )
    per_budget = tables_again * row_work * sum(1 / price for price in site_prices) + step / cheapest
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
