"""Model 3: the depot's and the sites' pipelines, the allocation over the
sites for a fixed depot stock, and the efficient curve. The mean pipelines,
the bounds and the checks are in `pipelines`, `bounds` and `checks`.

Reference: Svanberg, Section 3, equations (3.1)-(3.28).
"""

from __future__ import annotations

import bisect
import math
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from decimal import Decimal, localcontext
from itertools import chain

import numpy as np
import pandas as pd

from ...availability import (
    Distribution,
    decimal_fleet_systems_down_at,
    fleet_systems_at,
    insert_availability,
    share_up_availability,
)
from ...negative_binomial import decimal_log_negative_binomial
from ...pipeline_start import after_start, pay_for_start
from ...precision import decimal_context
from ...tails import Backorders, grouped_backorders, negative_binomial_backorder_moments
from ..single_site_multi_lru.compute import marginal_allocation
from ..single_site_single_lru.compute import (
    Columns,
    backorder_columns,
    backorder_table,
    check_finite_product,
    columns_table,
)
from ..single_site_single_lru.compute import (
    basket_for_availability_targets as _basket_for_availability_targets,
)
from ..single_site_single_lru.schema import SingleSiteSingleLRUInput
from .pipelines import (
    DEPOT_STOCK,
    _least_stocks,
    _most_held,
    check_computable,
    depot_demand_rate,
    depot_time,
    max_total_stock,
    pipeline_means,
    pipeline_start,
)
from .schema import DEPOT, DepotMultiSiteSingleLRUInput, Site

# not used in this module, but can be imported from it (tests/test_compute_names.py)
# isort: off
from ...availability import availability_findings, fleet_systems_down_work, pooled_units_checks  # noqa: F401
from ...checks import Check, out_of_range  # noqa: F401
from ...pipeline_start import ItemStart, PipelineStart, no_start, start_checks, starting_stocks  # noqa: F401
from ...precision import (  # noqa: F401
    check_pipelines_computable, pipeline_precision_checks, rounded_sum, rounding_checks,
)
from ...tails import levels_beyond  # noqa: F401
from ..single_site_multi_lru.compute import allocation_work, least_levels  # noqa: F401
from ..single_site_single_lru.compute import (  # noqa: F401
    DECIMAL_TABLE_ROW_WORK, LEVEL_BEYOND_WORK, SUMMED_ROW_WORK, as_work, basket_for_target, finite_or_inf,
    table_work,
)
from .bounds import (  # noqa: F401
    CURVE_WORK, POINT_WORK, SITE_WORK, _site_tables_work, availability_work, distinct_sites, least_backorders,
    most_relative_excess, most_variance_excess, site_pipeline_bounds, table_rows, work,
)
from .checks import (  # noqa: F401
    VARIANCE_TOLERANCE, approximation_check, empty_findings, postcheck, postcheck_findings, precision_checks,
    precompute, variance_below_mean,
)
from .pipelines import COST_CAP_TOLERANCE, raised_precision_needed  # noqa: F401
# isort: on


def depot_table(params: DepotMultiSiteSingleLRUInput, *, raised_precision: bool = False) -> pd.DataFrame:
    """Model 1's `backorder_table` for the depot (3.1): EBO_0 and VBO_0 for
    depot stock 0..s^max. At raised precision it holds `Decimal` values."""
    return backorder_table(_depot_input(params), raised_precision=raised_precision, decimal_values=raised_precision)


def _depot_input(params: DepotMultiSiteSingleLRUInput, least_stock: int = 0) -> SingleSiteSingleLRUInput:
    return SingleSiteSingleLRUInput(
        demand_rate=depot_demand_rate(params),
        repair_turnaround_time=depot_time(params),
        unit_price=params.unit_price,
        max_stock_level=least_stock + max_total_stock(params),
        item_name=DEPOT,
    )


def _depot_backorders(
    params: DepotMultiSiteSingleLRUInput, least_stock: int, *, raised_precision: bool
) -> tuple[np.ndarray, np.ndarray]:
    """`depot_table`'s EBO_0 and VBO_0 by depot stock, up to s^max above the depot's `least_stock`."""
    depot = backorder_columns(
        _depot_input(params, least_stock), raised_precision=raised_precision, decimal_values=raised_precision
    )
    return depot["expected_backorders"], depot["backorder_variance"]


def pipeline_moments(params: DepotMultiSiteSingleLRUInput, depot_ebo: float, depot_vbo: float) -> pd.DataFrame:
    """Mean (3.8) and variance (3.9) of each site's pipeline, given the
    depot's EBO_0(s_0) and VBO_0(s_0), in their arithmetic (`float` or
    `Decimal`, within `decimal_context()`); index `site_name`. `excess` is
    the variance less the mean, over the mean, formed without adding it to
    the mean, which would round it away where it is small."""
    columns = ["site_name", "pipeline_time", "mean", "variance", "excess"]
    return pd.DataFrame(_pipeline_moments(params, depot_ebo, depot_vbo), columns=columns).set_index("site_name")


def _pipeline_moments(
    params: DepotMultiSiteSingleLRUInput, depot_ebo: float, depot_vbo: float, sites: Sequence[Site] | None = None
) -> list[tuple]:
    """`pipeline_moments`' rows, each site's name first, for `sites` (all of them if None)."""
    number = type(depot_ebo)
    lam_0 = sum(number(site.demand_rate) for site in params.sites)
    t_db = number(params.transit_time_depot_to_site)
    rows = []
    for site in params.sites if sites is None else sites:
        lam_j = number(site.demand_rate)
        mean = lam_j * (t_db + depot_ebo / lam_0)
        above = (lam_j / lam_0) ** 2 * (depot_vbo - depot_ebo)
        excess = above / mean if mean > 0 else mean * 0
        rows.append((site.site_name, t_db + depot_ebo / lam_0, mean, mean + above, excess))
    return rows


def negative_binomial_table(
    name: str, mean: float, excess: float, unit_price: float, max_stock_level: int
) -> pd.DataFrame:
    """A site's backorder table for s = 0..max_stock_level when its pipeline is
    negative binomial with this mean and `excess` V - 1, its variance-to-mean
    ratio V less 1, above 0, (3.14)-(3.15). In doubles the backorder
    probability and EBO of every row are summed from their definitions, as
    Model 1's are
    (`logistics_optim.tails.negative_binomial_backorder_moments`); for a
    `Decimal` mean and excess they follow by Model 1's recursions from the
    probabilities, carried as their logarithms
    (`decimal_log_negative_binomial`), in the active decimal context."""
    return columns_table(negative_binomial_columns(mean, excess, max_stock_level), name, unit_price)


def negative_binomial_columns(mean: float, excess: float, max_stock_level: int) -> Columns:
    """`negative_binomial_table`'s computation: its columns as arrays."""
    if isinstance(mean, Decimal):
        p = [log.exp() for log in decimal_log_negative_binomial(mean, excess, max_stock_level + 1)]
        r = [1 - p[0]] * (max_stock_level + 1)
        ebo = [mean] * (max_stock_level + 1)
        for k in range(max_stock_level):
            r[k + 1] = r[k] - p[k + 1]
            ebo[k + 1] = ebo[k] - r[k]
        p, r, ebo = (np.array(column, dtype=object) for column in (p, r, ebo))
    else:
        p, r, ebo, *_ = negative_binomial_backorder_moments(mean, excess, 0, max_stock_level + 1)
    return {"p": p, "backorder_prob": r, "expected_backorders": ebo}


def empty_pipeline_table(name: str, mean: float, unit_price: float, max_stock_level: int) -> pd.DataFrame:
    """A site's backorder table when its pipeline mean is not positive: no
    transit time from the depot and no depot backorders in the arithmetic
    used, so the pipeline holds nothing and nothing is backordered. `mean`
    only gives the arithmetic (`float` or `Decimal`)."""
    return columns_table(empty_pipeline_columns(mean, max_stock_level), name, unit_price)


def empty_pipeline_columns(mean: float, max_stock_level: int) -> Columns:
    """`empty_pipeline_table`'s columns as arrays."""
    zeros = np.full(max_stock_level + 1, mean * 0)
    p = zeros.copy()
    p[0] += 1
    return {"p": p, "backorder_prob": zeros, "expected_backorders": zeros}


def site_pipelines(
    params: DepotMultiSiteSingleLRUInput, depot_stock: int, depot_ebo: float, depot_vbo: float
) -> dict[str, tuple]:
    """The distribution each site's pipeline is taken as, given the depot's
    EBO_0 and VBO_0 at `depot_stock` (see `site_tables`): `("empty",
    mean)`, `("poisson", pipeline_time)` with the time as a double, or
    `("negative binomial", mean, excess)` (`pipeline_moments`), in the arithmetic of the depot
    values (within `decimal_context()` for `Decimal`s)."""
    return _pipelines(params, depot_stock, depot_ebo, depot_vbo)


def _pipelines(
    params: DepotMultiSiteSingleLRUInput,
    depot_stock: int,
    depot_ebo: float,
    depot_vbo: float,
    sites: Sequence[Site] | None = None,
) -> dict[str, tuple]:
    """`site_pipelines` for `sites` (all of them if None)."""
    pipelines = {}
    with localcontext(decimal_context()):
        number = Decimal if isinstance(depot_ebo, Decimal) else float
        for site_name, time, *moments in _pipeline_moments(params, depot_ebo, depot_vbo, sites):
            mean, _, excess = map(number, moments)
            if mean <= 0:
                pipelines[site_name] = ("empty", mean)
                continue
            if params.approximation == "metric" or depot_stock == 0 or excess <= 0:
                pipelines[site_name] = ("poisson", float(time))
            else:
                pipelines[site_name] = ("negative binomial", mean, excess)
    return pipelines


def pipeline_distribution(demand_rate: float, pipeline: tuple, number: type = float) -> Distribution:
    """A site's pipeline (`site_pipelines`) as its mean and
    excess, its variance-to-mean ratio less 1, as
    `logistics_optim.availability` takes it, in
    `number`s (`float` or `Decimal`): an excess of 0 for a Poisson pipeline,
    with Model 1's mean, `demand_rate` times the pipeline time, and a mean
    of 0 for an empty one."""
    kind, *values = pipeline
    if kind == "empty":
        return number(0), number(0)
    if kind == "poisson":
        return number(demand_rate * values[0]), number(0)
    return tuple(values)


def site_tables(
    params: DepotMultiSiteSingleLRUInput,
    depot_stock: int,
    depot_ebo: float,
    depot_vbo: float,
    *,
    raised_precision: bool = False,
    levels: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Each site's backorder table for site stock 0..s^max - depot_stock
    (0..`levels` if given), given the depot's EBO_0 and VBO_0 at
    `depot_stock` (`site_pipelines`). A Poisson pipeline
    (3.10) is Model 1's `backorder_table` with T_j = T_db + EBO_0/lambda_0;
    a negative binomial one is `negative_binomial_table`. Where the
    depot's variance does not come out above its mean with the depot holding
    stock, which (3.11)-(3.12) rule out but doubles give where both are next to the
    smallest one or the depot's pipeline is a tiny fraction of a unit, the Poisson
    limit (3.16)-(3.17) is used. Where the mean is not positive (no transit
    time from the depot and EBO_0 at or below zero in the arithmetic used),
    `empty_pipeline_table`. Sites with the same demand rate have the same
    pipeline, and share one table, each with its own name. At raised precision the tables hold
    `Decimal` values, and `depot_ebo`/`depot_vbo` must be `Decimal`s."""
    if levels is None:
        levels = max_total_stock(params) - depot_stock
    levels_of = {site.demand_rate: levels for site in params.sites}
    columns = _site_columns(params, depot_stock, depot_ebo, depot_vbo, levels_of, raised_precision=raised_precision)
    return {name: columns_table(own, name, params.unit_price) for name, own in columns.items()}


def _site_columns(
    params: DepotMultiSiteSingleLRUInput,
    depot_stock: int,
    depot_ebo: float,
    depot_vbo: float,
    levels_of: Mapping[float, int],
    *,
    raised_precision: bool,
) -> dict[str, Columns]:
    """`site_tables`' computation: each site's columns as arrays, for site
    stock 0..`levels_of` its demand rate, the same ones for sites with the
    same pipeline."""
    pipelines = site_pipelines(params, depot_stock, depot_ebo, depot_vbo)
    columns: dict[str, Columns] = {}
    computed: dict[tuple, Columns] = {}
    with localcontext(decimal_context()):
        for site in params.sites:
            name, pipeline = site.site_name, pipelines[site.site_name]
            levels = levels_of[site.demand_rate]
            key = (site.demand_rate, pipeline)
            if key not in computed:
                kind, *values = pipeline
                if kind == "empty":
                    computed[key] = empty_pipeline_columns(values[0], levels)
                elif kind == "poisson":
                    poisson = SingleSiteSingleLRUInput(
                        demand_rate=site.demand_rate,
                        repair_turnaround_time=values[0],
                        unit_price=params.unit_price,
                        max_stock_level=levels,
                        item_name=name,
                    )
                    computed[key] = backorder_columns(
                        poisson, raised_precision=raised_precision, decimal_values=raised_precision
                    )
                else:
                    computed[key] = negative_binomial_columns(*values, levels)
            columns[name] = computed[key]
    return columns


def _site_backorders(
    params: DepotMultiSiteSingleLRUInput,
    depot: tuple[np.ndarray, np.ndarray],
    depot_stocks: Sequence[int],
    *,
    raised_precision: bool,
    least_stocks: Mapping[str, int] | None = None,
) -> Iterator[list[Backorders]]:
    """For each of the depot stocks, given the depot's EBO_0 and VBO_0 by
    depot stock, R and EBO of each site's table (`site_tables`), in the
    sites' order, from its stock in `least_stocks` on: the rows that the spares
    not bought for the depot reach. In doubles the tables of many depot
    stocks are computed together (`logistics_optim.tails.grouped_backorders`)."""
    depot_ebo, depot_vbo = depot
    least = _least_stocks(params, least_stocks)
    held = _most_held(params, least)
    starts = [least[site.site_name] for site in params.sites]
    top = least[DEPOT] + max_total_stock(params)

    def from_least(tables: Iterable[Backorders], stock: int) -> list[Backorders]:
        rows = [slice(start, start + top - stock + 1) for start in starts]
        return [Backorders(own.r[kept], own.ebo[kept]) for own, kept in zip(tables, rows, strict=True)]

    if raised_precision:
        for stock in depot_stocks:
            levels_of = {rate: top - stock + most for rate, most in held.items()}
            columns = _site_columns(params, stock, depot_ebo[stock], depot_vbo[stock], levels_of, raised_precision=True)
            tables = (Backorders(own["backorder_prob"], own["expected_backorders"]) for own in columns.values())
            yield from_least(tables, stock)
        return
    # sites with the same demand rate have the same pipeline
    distinct = {site.demand_rate: site for site in params.sites}
    places = {rate: place for place, rate in enumerate(distinct)}
    order = [places[site.demand_rate] for site in params.sites]
    sites = list(distinct.values())

    def pipelines(stock: int) -> list[tuple[float, float, int]]:
        taken = _pipelines(params, stock, depot_ebo[stock], depot_vbo[stock], sites)
        distributions = [pipeline_distribution(site.demand_rate, taken[site.site_name]) for site in sites]
        for site, (mean, _) in zip(sites, distributions, strict=True):
            check_finite_product(site.site_name, mean)
        return [
            (mean, excess, top - stock + 1 + held[site.demand_rate])
            for site, (mean, excess) in zip(sites, distributions, strict=True)
        ]

    for stock, tables in zip(depot_stocks, grouped_backorders(map(pipelines, depot_stocks)), strict=True):
        yield from_least((tables[place] for place in order), stock)


# an efficient or restricted curve before it is a table: its columns, and
# `total_stock`, the index, among them
Curve = dict[str, np.ndarray]
TOTAL_STOCK = "total_stock"
# a restricted curve's columns that say how its row was reached, which the efficient curve leaves out
STEP_COLUMNS = ("site_purchased", "marginal_value")


def _curve_table(curve: Curve) -> pd.DataFrame:
    columns = dict(curve)
    return pd.DataFrame(columns, index=pd.Index(columns.pop(TOTAL_STOCK), name=TOTAL_STOCK))


def _fixed_depot_curve(
    params: DepotMultiSiteSingleLRUInput,
    depot: tuple[np.ndarray, np.ndarray],
    depot_stock: int,
    tables: list[Backorders],
    least: Mapping[str, int],
) -> Curve:
    """`fixed_depot_solutions`' computation, given the depot's EBO_0 and
    VBO_0 by depot stock, and `tables`, the sites' R and EBO from their
    `least` stocks on (`_site_backorders`)."""
    depot_ebo, depot_vbo = (values[depot_stock] for values in depot)
    names = [site.site_name for site in params.sites]
    held = sum(least.values())
    levels = least[DEPOT] + max_total_stock(params) - depot_stock
    allocation = marginal_allocation(
        [params.unit_price] * len(names),
        [table.r for table in tables],
        [table.ebo for table in tables],
        params.unit_price * max(levels, 1),
    )
    # the costs added up may end a rounding below the cap, and one step more be taken
    steps = slice(levels + 1)
    total_stock = held - least[DEPOT] + depot_stock + np.arange(len(allocation.stock[steps]))
    return {
        TOTAL_STOCK: total_stock,
        DEPOT_STOCK: np.full(len(total_stock), depot_stock),
        **{f"stock_level_{name}": least[name] + allocation.stock[steps, j] for j, name in enumerate(names)},
        "site_purchased": allocation.purchased_names(names)[steps],
        "marginal_value": allocation.marginal_value[steps],
        "cumulative_cost": params.unit_price * (total_stock - held),
        "expected_backorders": allocation.expected_backorders[steps],
        "depot_expected_backorders": np.full(len(total_stock), float(depot_ebo)),
        "depot_backorder_variance": np.full(len(total_stock), float(depot_vbo)),
    }


def fixed_depot_solutions(
    params: DepotMultiSiteSingleLRUInput,
    depot_stock: int,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Section 3.4: with `depot_stock` spares at the depot, Model 2's
    `efficient_solutions` over the sites' tables for k = 0..s^max -
    depot_stock site spares. One row per total stock (index `total_stock`,
    depot_stock + k): the stock at the depot and at each site, the site
    bought at that step, its quotient, the cost and F(s_0, k), plus the
    depot's EBO_0 and VBO_0. From `least_stocks`, by `depot` and site name,
    the first row has them at the sites, `depot_stock` is at least the
    depot's, and the cost, with `cost_cap` and s^max, counts the spares
    above them; `total_stock` and the stocks are what is held in all."""
    least = _least_stocks(params, least_stocks)
    lowest = least[DEPOT]
    if not lowest <= depot_stock <= lowest + max_total_stock(params):
        raise ValueError(f"depot_stock must be between {lowest} and {lowest + max_total_stock(params)}")
    check_computable(params, raised_precision=raised_precision)
    depot = _depot_backorders(params, lowest, raised_precision=raised_precision)
    (tables,) = _site_backorders(params, depot, [depot_stock], raised_precision=raised_precision, least_stocks=least)
    return _curve_table(_fixed_depot_curve(params, depot, depot_stock, tables, least))


class FewestBackorders:
    """The fewest expected backorders found so far at each number of spares
    at the depot and above the sites' least stocks, over the restricted
    curves of the `depot_stocks` in turn."""

    def __init__(self, depot_stocks: range) -> None:
        self.lowest = depot_stocks.start
        self.found = np.full(len(depot_stocks), math.inf)

    def add(self, depot_stock: int, backorders: np.ndarray) -> bool:
        """Whether the curve has fewer than those before it anywhere."""
        found = self.found[depot_stock - self.lowest :]
        fewer = bool((backorders < found).any())
        np.minimum(found, backorders, out=found)
        return fewer

    def settled(self, depot_stock: int, at_least: np.ndarray) -> bool:
        """Whether no curve from `depot_stock` on has fewer anywhere, where
        none has fewer than `at_least` with k = 0, 1, ... spares at the sites
        (`_least_backorders`): of all of them the one at `depot_stock` leaves
        the most spares for the sites, and of equal rows the first is kept."""
        found = self.found[depot_stock - self.lowest :]
        return bool((at_least[: len(found)] >= found).all())


def restricted_curves(
    params: DepotMultiSiteSingleLRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> Iterator[pd.DataFrame]:
    """`fixed_depot_solutions` for depot stock 0, 1, ..., s^max, in turn,
    each above the depot's of `least_stocks`."""
    least = _least_stocks(params, least_stocks)
    for curve in _restricted_curves(params, least, raised_precision=raised_precision):
        yield _curve_table(curve)


def _restricted_curves(
    params: DepotMultiSiteSingleLRUInput, least: Mapping[str, int], *, raised_precision: bool, all_of_them: bool = True
) -> Iterator[Curve]:
    """`restricted_curves`' computation, or without `all_of_them` in doubles
    only the curves up to the depot stock from which none can have a row
    that `_least_at_each_stock` keeps (`FewestBackorders`)."""
    check_computable(params, raised_precision=raised_precision)
    depot = _depot_backorders(params, least[DEPOT], raised_precision=raised_precision)
    depot_stocks = range(least[DEPOT], least[DEPOT] + max_total_stock(params) + 1)
    to_the_end = all_of_them or raised_precision
    tables = chain.from_iterable(
        _site_backorders(params, depot, ahead, raised_precision=raised_precision, least_stocks=least)
        for ahead in ([depot_stocks] if to_the_end else _doubling_runs(depot_stocks, _first_run(params, depot_stocks)))
    )
    fewest = FewestBackorders(depot_stocks)
    at_least = None
    for depot_stock, own in zip(depot_stocks, tables, strict=True):
        curve = _fixed_depot_curve(params, depot, depot_stock, own, least)
        yield curve
        # while a curve has fewer backorders somewhere, the next one most likely has too
        if to_the_end or fewest.add(depot_stock, curve["expected_backorders"]) or depot_stock == depot_stocks[-1]:
            continue
        if at_least is None:
            at_least = _least_backorders(params, depot, least)
        if fewest.settled(depot_stock + 1, at_least):
            return


def _doubling_runs(passes: Sequence, first: int) -> Iterator[Sequence]:
    """A loop's `passes` in runs whose tables are computed together, where
    the loop may end early: `first` of them, and then each run twice as long
    as the one before, so that there are few runs however long the loop."""
    while passes:
        yield passes[:first]
        passes, first = passes[first:], 2 * first


def _first_run(params: DepotMultiSiteSingleLRUInput, depot_stocks: range) -> int:
    """The depot stocks up to three standard deviations above the depot's
    mean, where few units wait there and most loops have ended, and a few more."""
    mean = pipeline_means(params)[DEPOT]
    enough = math.ceil(min(mean + 3 * math.sqrt(mean), depot_stocks.stop))
    return max(enough - depot_stocks.start, 0) + 8


# the rounding allowed for between two sums of backorders, as a share of them: far more than a table's own, which
# grows with how many levels its sums take, some standard deviations of its pipeline
BACKORDER_ROUNDING = 1e-9


def least_site_backorders(
    demand_rates: Sequence[float], waiting: float, starts: Sequence[int], spares: int, largest_mean: float
) -> np.ndarray:
    """At most the sites' expected backorders added up with k = 0..`spares`
    spares above their `starts`, wherever they are, when no site waits less
    than `waiting` for a spare and no pipeline's mean is above
    `largest_mean`, less what rounding can make of them: Model 2's
    allocation over Poisson pipelines of that time. A pipeline with a larger
    mean has no fewer backorders at any stock, nor has a negative binomial
    one with the same mean, a Poisson whose mean varies."""
    pipelines = [(rate * waiting, 0.0, start + spares + 1) for rate, start in zip(demand_rates, starts, strict=True)]
    (tables,) = grouped_backorders([pipelines])
    allocation = marginal_allocation(
        [1.0] * len(starts),
        [table.r[start:] for table, start in zip(tables, starts, strict=True)],
        [table.ebo[start:] for table, start in zip(tables, starts, strict=True)],
        float(max(spares, 1)),
    )
    rounding = BACKORDER_ROUNDING * (1 + math.sqrt(largest_mean))
    return allocation.expected_backorders[: spares + 1] * max(0.0, 1 - rounding)


def _least_backorders(
    params: DepotMultiSiteSingleLRUInput, depot: tuple[np.ndarray, np.ndarray], least: Mapping[str, int]
) -> np.ndarray:
    """`least_site_backorders` of every restricted curve, with 0..s^max
    spares above the sites' `least` stocks: no site waits less for the depot
    than with the depot's fewest backorders."""
    return least_site_backorders(
        [site.demand_rate for site in params.sites],
        params.transit_time_depot_to_site + depot[0].min() / depot_demand_rate(params),
        [least[site.site_name] for site in params.sites],
        max_total_stock(params),
        max(pipeline_means(params).values()),
    )


def efficient_curve(restricted: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Section 3.5 from the restricted curves (`fixed_depot_solutions`
    tables, one per depot stock): at each total stock, the row with the
    least expected backorders (3.28) — of equal ones, the one met first —
    and `efficient`, whether its point (cost, expected backorders) lies on
    the southwestern boundary of the convex hull of all of them (a vertex
    or on an edge).

    Takes the tables, not the schema, so the same function runs on
    restricted curves computed any other way, as long as each has a row and
    they have the same columns, `STEP_COLUMNS` aside; `ValueError` if not."""
    return _with_boundary(_least_at_each_stock(_curves_of(restricted)))


def _curves_of(restricted: Iterable[pd.DataFrame]) -> Iterator[Curve]:
    expected: set | None = None
    for table in restricted:
        columns = set(table.columns) - set(STEP_COLUMNS)
        expected = columns if expected is None else expected
        if table.empty or columns != expected:
            raise ValueError("every table of restricted must have a row, and the same columns as the first")
        yield {TOTAL_STOCK: table.index.to_numpy()} | {name: table[name].to_numpy() for name in table}


def _least_at_each_stock(curves: Iterable[Curve]) -> Curve:
    """(3.28): at each total stock, the row with the least expected
    backorders, of equal ones the one met first, holding one curve and the
    best rows so far at a time."""
    best: Curve | None = None
    for curve in curves:
        stock = curve[TOTAL_STOCK]
        if best is None:
            best = _in_order_of_stock({name: curve[name] for name in curve if name not in STEP_COLUMNS})
            continue
        at = np.minimum(np.searchsorted(best[TOTAL_STOCK], stock), len(best[TOTAL_STOCK]) - 1)
        known = best[TOTAL_STOCK][at] == stock
        better = known & (curve["expected_backorders"] < best["expected_backorders"][at])
        if better.any():
            for name, column in best.items():
                # a table's whole numbers may be integers where the next one's are doubles
                best[name] = column.astype(np.result_type(column, curve[name]), copy=False)
                best[name][at[better]] = curve[name][better]
        if not known.all():
            best = _in_order_of_stock(
                {name: np.concatenate([column, curve[name][~known]]) for name, column in best.items()}
            )
    if best is None:
        raise ValueError("restricted must hold at least one table")
    return best


def _in_order_of_stock(curve: Curve) -> Curve:
    order = np.argsort(curve[TOTAL_STOCK], kind="stable")
    return {name: column[order] for name, column in curve.items()}


def _with_boundary(curve: Curve) -> pd.DataFrame:
    table = _curve_table(curve)
    table["efficient"] = southwest_boundary(table["cumulative_cost"].tolist(), table["expected_backorders"].tolist())
    return table


# a point counts as lying on a hull edge within this share of the edge's drop
COLLINEAR_TOLERANCE = 1e-9
# and within this many units in the last place of the edge's height there
ROUNDING_ULPS = 64


def southwest_boundary(x: list[float], y: list[float]) -> list[bool]:
    """The points on the southwestern boundary of the convex hull (given
    with x ascending, and y ascending among equal x), from the first point
    to the first lowest one: its vertices and the points lying on its
    edges, within `COLLINEAR_TOLERANCE` of the edge's drop plus
    `ROUNDING_ULPS` of rounding. Equal points are all on it or all off it."""
    end = min(range(len(y)), key=y.__getitem__)
    # the vertices, with no tolerance: a point kept for being nearly on an edge would let the
    # next turn be judged against a segment of rounding noise
    vertices: list[int] = []
    for i in range(end + 1):
        while len(vertices) >= 2:
            a, b = vertices[-2], vertices[-1]
            if (x[b] - x[a]) * (y[i] - y[a]) > (y[b] - y[a]) * (x[i] - x[a]):
                break
            vertices.pop()
        vertices.append(i)
    corners = [x[v] for v in vertices]
    on_boundary = []
    for px, py in zip(x, y):
        if px > x[end]:
            on_boundary.append(False)
            continue
        k = min(bisect.bisect_right(corners, px), len(vertices) - 1)
        a, b = vertices[max(k - 1, 0)], vertices[k]
        line = y[a] if x[b] == x[a] else y[a] + (y[b] - y[a]) * (px - x[a]) / (x[b] - x[a])
        # a share of the edge's drop, its shape not its height, and the rounding of the line itself
        allowance = COLLINEAR_TOLERANCE * abs(y[a] - y[b]) + ROUNDING_ULPS * sys.float_info.epsilon * abs(line)
        on_boundary.append(py <= line + allowance)
    return on_boundary


def analytic_efficient_curve(
    params: DepotMultiSiteSingleLRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """`efficient_curve(restricted_curves(params))`, computed on arrays, in
    doubles without the depot stocks that can give no row of it, at
    raised precision if asked, with `availability` when `number_of_systems` is given: the
    expected share of the whole fleet that is up (`systems_down`);
    `ValueError` before anything is computed if the input cannot be
    (`check_computable`). With `least_stocks`, by `depot` and site name, the
    curve starts there at a cost of 0 and holds no less anywhere: its costs
    and `cost_cap` count the spares bought above them. With
    `start_at_pipeline_mean` it starts from `pipeline_start`'s stocks, which
    its costs and `cost_cap` count too."""
    check_computable(params, raised_precision=raised_precision)
    params, least, start_cost = after_start(params, pipeline_start(params, least_stocks))
    table = _with_boundary(
        _least_at_each_stock(_restricted_curves(params, least, raised_precision=raised_precision, all_of_them=False))
    )
    if params.number_of_systems is not None:
        table = insert_availability(table, _fleet(params, table, raised_precision=raised_precision)["availability"])
    return pay_for_start(table, start_cost)


def systems_down(
    params: DepotMultiSiteSingleLRUInput, table: pd.DataFrame, *, raised_precision: bool = False
) -> pd.Series:
    """E[min(B, N)] at each row of an efficient-curve `table`, B the sites'
    backorders added up and N = `number_of_systems`, the whole fleet: each
    site's backorders from the distribution its pipeline is taken as at
    the row's depot stock (`site_pipelines`), the sites taken as independent
    (`fleet_systems`; at raised precision `decimal_fleet_systems_down`, from
    `site_tables` up to the largest site stock there): this package's
    assumption, as the approximation gives no joint distribution of the
    sites; for two positively quadrant dependent sites it understates the
    share up against the same marginals joined as they are. In the
    arithmetic of the run (`Decimal`s at raised precision)."""
    return _fleet(params, table, raised_precision=raised_precision)["systems_down"]


def rows_by_value(values: np.ndarray) -> Iterator[tuple[float, np.ndarray]]:
    """Each distinct value with the positions that hold it, ascending."""
    distinct, counts = np.unique(values, return_counts=True)
    positions = np.split(np.argsort(values, kind="stable"), np.cumsum(counts)[:-1])
    return zip(distinct.tolist(), positions, strict=True)


def _fleet(params: DepotMultiSiteSingleLRUInput, table: pd.DataFrame, *, raised_precision: bool) -> pd.DataFrame:
    """`systems_down` and the `availability` it gives, at each row of `table`."""
    fleet = params.number_of_systems
    # a table from least stocks has depot stocks beyond s^max
    beyond = max(0, int(table[DEPOT_STOCK].max()) - max_total_stock(params))
    depot = _depot_backorders(params, beyond, raised_precision=raised_precision)
    site_stocks = table[[f"stock_level_{site.site_name}" for site in params.sites]].to_numpy(dtype=int)
    number = Decimal if raised_precision else float
    down, up = np.empty(len(table), dtype=object if raised_precision else float), np.empty(len(table))
    for depot_stock, rows in rows_by_value(table[DEPOT_STOCK].to_numpy(dtype=int)):
        levels = site_stocks[rows]
        depot_ebo, depot_vbo = (values[depot_stock] for values in depot)
        pipelines = site_pipelines(params, depot_stock, depot_ebo, depot_vbo)
        distributions = {
            site.site_name: pipeline_distribution(site.demand_rate, pipelines[site.site_name], number)
            for site in params.sites
        }
        if raised_precision:
            levels_of = dict.fromkeys((site.demand_rate for site in params.sites), int(levels.max()))
            columns = _site_columns(params, depot_stock, depot_ebo, depot_vbo, levels_of, raised_precision=True)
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


def basket_for_availability_targets(table: pd.DataFrame, availability_targets: list[float]) -> pd.DataFrame:
    """Model 1's function of the same name on the efficient-curve table,
    with its `stock_level` column renamed to `total_stock`: the cheapest
    total stock whose best split meets each target. Model 3 has a stock
    level per location instead (`stock_level_depot`, `stock_level_<site>`)."""
    baskets = _basket_for_availability_targets(table, availability_targets)
    return baskets.rename(columns={"stock_level": "total_stock"})
