"""Model 5: the source's three steps for the efficient curve of a depot
holding the workshop, spare LRUs and spare SRUs, and several sites holding
spare LRUs. Step 3 is here, Steps 1 and 2 in `depot`; the mean pipelines, the
bounds and the checks are in `pipelines`, `bounds` and `checks`.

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
    decimal_fleet_systems_down_at,
    fleet_systems_at,
    insert_availability,
    share_up_availability,
)
from ...pipeline_start import after_start, pay_for_start
from ...precision import decimal_context
from ...tails import Backorders, grouped_backorders
from ..depot_multi_site_single_lru.compute import (
    FewestBackorders,
    empty_pipeline_columns,
    least_site_backorders,
    rows_by_value,
)
from ..depot_multi_site_single_lru.schema import DEPOT
from ..single_site_multi_lru.compute import marginal_allocation
from ..single_site_single_lru.compute import (
    Columns,
    columns_table,
    shared_backorder_columns,
)
from ..single_site_single_lru.schema import SingleSiteSingleLRUInput
from ..single_site_single_lru_multi_sru.compute import efficient_points
from .depot import (
    Curve,
    _columns,
    _concatenated,
    _poisson_pipeline,
    _sru_stock,
    _stacked,
    depot_solutions,
)
from .pipelines import (
    DEPOT_STOCK,
    _least_stocks,
    _most_site_spares,
    _one_lru_price,
    _sites_budget,
    _sru_cost,
    check_computable,
    cost_cap_allowance,
    lru_demand_rate,
    pipeline_means,
    pipeline_start,
    site_spares_within,
)
from .schema import DepotMultiSiteSingleLRUMultiSRUInput, Site

# not used in this module, but can be imported from it (tests/test_compute_names.py)
# isort: off
from ...availability import availability_findings, fleet_systems_down_work, pooled_units_checks  # noqa: F401
from ...checks import Check, out_of_range  # noqa: F401
from ...input_paths import PATHS_AGREE_WITHIN  # noqa: F401
from ...pipeline_start import ItemStart, PipelineStart, start_checks, starting_stocks  # noqa: F401
from ...precision import (  # noqa: F401
    check_pipelines_computable, pipeline_precision_checks, rounded_sum, rounding_checks,
)
from ...tails import levels_beyond  # noqa: F401
from ..depot_multi_site_single_lru.compute import COST_CAP_TOLERANCE, least_backorders  # noqa: F401
from ..single_site_multi_lru.compute import (  # noqa: F401
    allocation_steps, allocation_work, least_levels, sum_over_states,
)
from ..single_site_single_lru.compute import (  # noqa: F401
    DECIMAL_TABLE_ROW_WORK, LEVEL_BEYOND_WORK, SUMMED_ROW_WORK, TABLE_WORK, as_work, backorder_columns,
    basket_for_target, check_finite_product, finite_or_inf,
)
from ..single_site_single_lru_multi_sru.compute import (  # noqa: F401
    CURVE_SRU_WORK, POINT_SRU_WORK, POINT_WORK, RUN_WORK, basket_for_availability_targets, efficient_curve,
    lru_spares_within, max_sru_stock, sru_levels, sru_steps, sru_tables, step_1_work,
    table_rows as _workshop_table_rows,
)
from ..single_site_single_lru_multi_sru.schema import SingleSiteSingleLRUMultiSRUInput  # noqa: F401
from .bounds import (  # noqa: F401
    CURVE_SITE_WORK, CURVE_WORK, DEPOT_CURVE_WORK, STEP_2_ROWS_COMPUTED, STEPS_1_2_PAY_OFF,
    STEPS_1_2_WORK_COMPUTED, _availability_terms, _depot_table_work, _every_point_work, _least_means, _row_work,
    _site_tables_work, _sites_budgets, _steps_1_2_computed, steps_1_2_work, table_rows, work,
)
from .checks import (  # noqa: F401
    _default_checks, _path_checks, _precision_checks, approximation_check, postcheck, precompute,
    sru_rate_checks,
)
from .depot import (  # noqa: F401
    _depot_backorders, _depot_curve, _depot_curves, _depot_lru_columns, _depot_pipeline_time, _sru_steps,
    depot_curves, depot_lru_table, sru_solutions,
)
from .pipelines import _of_srus, depot_time, raised_precision_needed, workshop_input  # noqa: F401
# isort: on


def lru_cost(params: DepotMultiSiteSingleLRUMultiSRUInput, depot_stock: int, site_stock: pd.DataFrame) -> np.ndarray:
    """c_00 s_00 + sum_j c_0j s_0j for each row of `site_stock` (one
    `stock_level_<site_name>` column per site), the spares at each price
    counted first, so that two stocks with as many spares at every price
    cost exactly the same."""
    columns = [f"stock_level_{site.site_name}" for site in params.sites]
    return _lru_cost(params, depot_stock, site_stock[columns].to_numpy())


def _lru_cost(params: DepotMultiSiteSingleLRUMultiSRUInput, depot_stock: int, site_stock: np.ndarray) -> np.ndarray:
    """`lru_cost` with a column of `site_stock` per site, in their order."""
    counts: dict[float, np.ndarray] = {params.depot_unit_price: np.full(len(site_stock), depot_stock)}
    for j, site in enumerate(params.sites):
        counts[site.unit_price] = counts.get(site.unit_price, 0) + site_stock[:, j]
    return sum(price * count for price, count in sorted(counts.items()))


def site_tables(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
    depot_ebo: float,
    max_stock_levels: dict[str, int],
    *,
    raised_precision: bool = False,
) -> dict[str, pd.DataFrame]:
    """Each site's backorder table for its stock 0..max_stock_levels[name],
    with its price c_0j, given the depot's EBO_00: its pipeline is Poisson
    with mean (5.3), Model 1's `backorder_table` with lambda_0j and T_db +
    EBO_00 / lambda_00 as the time. Empty (`empty_pipeline_table`) where
    that time is not positive as a double, which only happens with no
    transit time from the depot. Sites with the same demand rate and
    stock levels share one computation, as in Model 1's
    `backorder_tables`. At raised
    precision the tables hold `Decimal` values."""
    columns = _site_columns(params, depot_ebo, max_stock_levels, raised_precision=raised_precision)
    return {
        site.site_name: columns_table(columns[site.site_name], site.site_name, site.unit_price) for site in params.sites
    }


def _site_columns(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
    depot_ebo: float,
    max_stock_levels: dict[str, int],
    *,
    raised_precision: bool,
) -> dict[str, Columns]:
    """`site_tables`' computation: each site's columns as arrays, the same
    ones for sites with the same pipeline and stock levels."""
    pipeline_time = params.transit_time_depot_to_site + depot_ebo / lru_demand_rate(params)
    if pipeline_time <= 0:
        zero = Decimal(0) if raised_precision else 0.0
        return {site.site_name: empty_pipeline_columns(zero, max_stock_levels[site.site_name]) for site in params.sites}
    inputs = [
        SingleSiteSingleLRUInput(
            demand_rate=site.demand_rate,
            repair_turnaround_time=pipeline_time,
            unit_price=site.unit_price,
            max_stock_level=max_stock_levels[site.site_name],
            item_name=site.site_name,
        )
        for site in params.sites
    ]
    columns = shared_backorder_columns(inputs, raised_precision=raised_precision, decimal_values=raised_precision)
    return {site.site_name: own for site, own in zip(params.sites, columns, strict=True)}


def _site_backorders(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
    solutions: Iterable[Mapping],
    least: Mapping[str, int],
    *,
    raised_precision: bool,
) -> Iterator[list[Backorders]]:
    """For each of Step 2's solutions in turn, R and EBO of each site's
    table (`site_tables`), in the sites' order, from the site's `least`
    stock on, one row past what the budget pays for at each site, so that
    the step crossing it can be taken; in doubles many solutions' tables
    together (`logistics_optim.tails.grouped_backorders`)."""
    arguments = (
        (
            float(solution["depot_expected_backorders"]),
            {
                name: least[name] + level + 1
                for name, level in site_spares_within(params, _sites_budget(params, solution, least)).items()
            },
        )
        for solution in solutions
    )
    starts = [least[site.site_name] for site in params.sites]
    if raised_precision:
        for depot_ebo, levels in arguments:
            columns = _site_columns(params, depot_ebo, levels, raised_precision=True)
            yield [
                Backorders(own["backorder_prob"][start:], own["expected_backorders"][start:])
                for own, start in zip(columns.values(), starts, strict=True)
            ]
        return
    lam_00 = lru_demand_rate(params)
    # sites with the same demand rate, price and least stock have the same pipeline and stock levels
    keys = [(site.demand_rate, site.unit_price, start) for site, start in zip(params.sites, starts, strict=True)]
    distinct = dict(zip(keys, params.sites, strict=True))
    places = {key: place for place, key in enumerate(distinct)}
    order = [places[key] for key in keys]
    pipelines = (
        [
            _poisson_pipeline(
                site.site_name,
                site.demand_rate,
                params.transit_time_depot_to_site + depot_ebo / lam_00,
                levels[site.site_name] + 1,
            )
            for site in distinct.values()
        ]
        for depot_ebo, levels in arguments
    )
    for tables in grouped_backorders(pipelines):
        yield [
            Backorders(tables[place].r[start:], tables[place].ebo[start:])
            for place, start in zip(order, starts, strict=True)
        ]


def site_distribution(
    params: DepotMultiSiteSingleLRUMultiSRUInput, site: Site, depot_ebo: float, number: type = float
) -> Distribution:
    """The site's pipeline in `site_tables` as its mean and
    excess, 0 for a Poisson pipeline, in `number`s (`float` or `Decimal`), as
    `logistics_optim.availability` takes it: a mean of 0 where the
    pipeline is empty."""
    pipeline_time = params.transit_time_depot_to_site + depot_ebo / lru_demand_rate(params)
    return number(site.demand_rate * max(pipeline_time, 0.0)), number(0)


def site_curve(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
    depot_solution: pd.Series,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Step 3 for one of Step 2's solutions (a row of `depot_solutions`):
    Model 2's `efficient_solutions` over `site_tables`, each site at its own
    price, for k = 0, 1, ... site spares while the total cost is within
    `cost_cap`; the step that crosses it ends the source's sequence and is
    dropped, as in Step 1. One row per k: the depot's, every site's and
    every SRU's stock, `sru_step`, `cumulative_cost` (`lru_cost` and the
    SRUs'), `expected_backorders` (5.6), the solution's
    `depot_expected_backorders`, `sru_expected_backorders` and
    `depot_distribution`, and `site_distribution` (`poisson` or `empty`).
    From `least_stocks`, those `depot_solutions` was given, k = 0 has them at
    the sites."""
    least = _least_stocks(params, least_stocks)
    (tables,) = _site_backorders(params, [depot_solution], least, raised_precision=raised_precision)
    return pd.DataFrame(_columns(_site_curve(params, depot_solution, tables, least)))


def _site_curve(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
    depot_solution: Mapping,
    tables: list[Backorders],
    least: Mapping[str, int],
) -> Curve:
    """`site_curve`'s computation, on arrays, given the sites' R and EBO
    from their `least` stocks on (`_site_backorders`)."""
    depot_stock = int(depot_solution[DEPOT_STOCK])
    budget = _sites_budget(params, depot_solution, least)
    depot_ebo = float(depot_solution["depot_expected_backorders"])
    prices = [site.unit_price for site in params.sites]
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
    empty = params.transit_time_depot_to_site + depot_ebo / lru_demand_rate(params) <= 0
    return {
        DEPOT_STOCK: depot_stock,
        **{f"stock_level_{site.site_name}": least[site.site_name] + stock[:, j] for j, site in enumerate(params.sites)},
        **_sru_stock(params, depot_solution),
        "sru_step": int(depot_solution["sru_step"]),
        "cumulative_cost": cost[within],
        "expected_backorders": allocation.expected_backorders[within],
        "depot_expected_backorders": depot_ebo,
        "sru_expected_backorders": float(depot_solution["sru_expected_backorders"]),
        "depot_distribution": depot_solution["depot_distribution"],
        "site_distribution": "empty" if empty else "poisson",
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
    params: DepotMultiSiteSingleLRUMultiSRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> Iterator[pd.DataFrame]:
    """Step 3's curves, gathered by SRU solution: for each SRU solution that
    one of Step 2's efficient solutions has, in turn, the `site_curve`s of
    those solutions, keeping at each cost the row with the least expected
    backorders (of equal ones, the one with the least depot stock). A point
    left out has the same cost as one kept and no fewer expected
    backorders, so the convex hull of all of Step 3's points is that of
    these. With one LRU price everywhere, a cost is a total LRU stock."""
    least = _least_stocks(params, least_stocks)
    for curve in _restricted_curves(params, least, raised_precision=raised_precision):
        yield pd.DataFrame(curve)


def _restricted_curves(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
    least: Mapping[str, int],
    *,
    raised_precision: bool,
    all_of_them: bool = True,
) -> Iterator[Columns]:
    """`restricted_curves`' computation, or without `all_of_them` in doubles
    without the depot stocks that can have no row in it (`_site_curves`)."""
    check_computable(params, raised_precision=raised_precision)
    step_2 = depot_solutions(params, raised_precision=raised_precision, least_stocks=least)
    efficient = step_2[step_2["efficient"]].sort_values(["sru_step", DEPOT_STOCK]).to_dict("records")
    tables = _site_backorders(params, efficient, least, raised_precision=raised_precision)
    at_least = None
    if not (all_of_them or raised_precision) and _one_lru_price(params):
        at_least = cache(lambda: _least_backorders(params, efficient, least))
    for _, solutions in groupby(zip(efficient, tables, strict=True), key=lambda pair: pair[0]["sru_step"]):
        yield _least_at_each_cost(_site_curves(params, solutions, least, at_least))


def _least_backorders(
    params: DepotMultiSiteSingleLRUMultiSRUInput, efficient: list[dict], least: Mapping[str, int]
) -> np.ndarray:
    """Model 3's `least_site_backorders` of every one of Step 3's curves,
    with 0, 1, ... spares above the sites' `least` stocks: no site waits less
    for the depot than with the fewest backorders there of Step 2's
    `efficient` solutions."""
    fewest = min(solution["depot_expected_backorders"] for solution in efficient)
    return least_site_backorders(
        [site.demand_rate for site in params.sites],
        params.transit_time_depot_to_site + fewest / lru_demand_rate(params),
        [least[site.site_name] for site in params.sites],
        # one more than `site_spares_within` counts, whose rounding is not that of a curve's costs
        _most_site_spares(params, params.cost_cap) + 1,
        max(pipeline_means(params).values()),
    )


def _site_curves(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
    solutions: Iterable[tuple[dict, list[Backorders]]],
    least: Mapping[str, int],
    at_least: Callable[[], np.ndarray] | None,
) -> Iterator[Curve]:
    """The `_site_curve`s of one SRU solution's depot stocks, in turn. Given
    `at_least` (`_least_backorders`), which needs one LRU price everywhere,
    so that each LRU stock has one cost, only up to the depot stock from
    which none can have a row that `_least_at_each_cost` keeps."""
    fewest, fewer = None, True
    for solution, own in solutions:
        depot_stock = solution[DEPOT_STOCK]
        if at_least is not None and fewest is None:
            # a place for every LRU stock whose cost is within the cap, as `_site_curve` has it
            cap = params.cost_cap + cost_cap_allowance(params)
            stocks = depot_stock - least[DEPOT] + np.arange(math.floor(cap / params.depot_unit_price) + 2)
            costs = params.depot_unit_price * stocks + _sru_cost(params, solution, least)
            fewest = FewestBackorders(range(depot_stock, depot_stock + np.count_nonzero(costs <= cap)))
        # while a curve has fewer backorders somewhere, the next one most likely has too
        elif not fewer and fewest.settled(depot_stock, at_least()):
            return
        curve = _site_curve(params, solution, own, least)
        yield curve
        if fewest is not None:
            fewer = fewest.add(depot_stock, curve["expected_backorders"])


def analytic_efficient_curve(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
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
    site and SRU name, the curve starts there at a cost of 0 and holds no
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
    params: DepotMultiSiteSingleLRUMultiSRUInput, table: pd.DataFrame, *, raised_precision: bool = False
) -> pd.Series:
    """E[min(B, N)] at each row of a Step 3 `table`, B the sites'
    backorders added up (5.6) and N = `number_of_systems`, the whole fleet:
    each site's backorders from its Poisson pipeline given the row's
    EBO_00 (`site_distribution`), the sites taken as independent
    (`fleet_systems`; at raised precision `decimal_fleet_systems_down`, from
    `site_tables` up to the row's largest stock at that site): this
    package's assumption, as METRIC gives no joint distribution of the
    sites; for two positively quadrant dependent sites it understates the
    share up against the same marginals joined as they are. In the
    arithmetic of the run (`Decimal`s at raised precision)."""
    return _fleet(params, table, raised_precision=raised_precision)["systems_down"]


def _fleet(
    params: DepotMultiSiteSingleLRUMultiSRUInput, table: pd.DataFrame, *, raised_precision: bool
) -> pd.DataFrame:
    """`systems_down` and the `availability` it gives, at each row of `table`."""
    fleet = params.number_of_systems
    names = [site.site_name for site in params.sites]
    site_stocks = table[[f"stock_level_{name}" for name in names]].to_numpy(dtype=int)
    number = Decimal if raised_precision else float
    down, up = np.empty(len(table), dtype=object if raised_precision else float), np.empty(len(table))
    for depot_ebo, rows in rows_by_value(table["depot_expected_backorders"].to_numpy(dtype=float)):
        levels = site_stocks[rows]
        distributions = {site.site_name: site_distribution(params, site, depot_ebo, number) for site in params.sites}
        if raised_precision:
            tops = dict(zip(names, levels.max(axis=0).tolist(), strict=True))
            columns = _site_columns(params, depot_ebo, tops, raised_precision=True)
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
