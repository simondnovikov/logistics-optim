"""Model 3: how many rows the efficient curve can have and how much work it takes, before it is computed.

Reference: Svanberg, Section 3.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from ...availability import fleet_systems_down_work
from ...pipeline_start import after_start
from ...tails import levels_beyond
from ..single_site_multi_lru.compute import allocation_work
from ..single_site_single_lru.compute import (
    DECIMAL_TABLE_ROW_WORK,
    LEVEL_BEYOND_WORK,
    SUMMED_ROW_WORK,
    as_work,
    finite_or_inf,
    table_work,
)
from .pipelines import (
    _least_stocks,
    _most_held,
    depot_demand_rate,
    depot_time,
    max_total_stock,
    pipeline_means,
    pipeline_start,
)
from .schema import DEPOT, DepotMultiSiteSingleLRUInput


def table_rows(params: DepotMultiSiteSingleLRUInput, *, raised_precision: bool = False) -> int:
    """Rows `analytic_efficient_curve` will have, known without computing
    it: one per total stock level 0..s^max, or from where
    `start_at_pipeline_mean` starts it."""
    params, *_ = after_start(params, pipeline_start(params))
    return max_total_stock(params) + 1


# The work of one restricted curve beyond its tables and its allocation (the
# sites' pipeline moments, the curve's table, merging it into the best), in
# the unit of Model 1's `work`
CURVE_WORK = 2500.0
# and of each site's table and allocation at one depot stock, beyond their rows
SITE_WORK = 600.0
# of one point of the efficient curve
POINT_WORK = 3.0


def least_backorders(mean: float, stock: float) -> float:
    """At least the expected backorders of a pipeline with this mean at any
    stock up to `stock`: EBO(s) >= E[X] - s."""
    return max(0.0, mean - stock)


def most_variance_excess(mean: float, stock: float) -> float:
    """At least VBO(s) - EBO(s) of a Poisson pipeline with this mean at any
    stock up to `stock`: VBO is at most the mean, and EBO at least the mean
    less the stock."""
    return min(mean, stock)


def most_relative_excess(mean: float) -> float:
    """At least (VBO(s) - EBO(s)) / EBO(s) of a Poisson pipeline with this
    mean at any stock: its standard deviation plus 1 (checked over means
    from 1e-8 to 1e7, where it is at most 0.87 of that)."""
    return math.sqrt(mean) + 1


def site_pipeline_bounds(
    params: DepotMultiSiteSingleLRUInput, *, least_stocks: Mapping[str, int] | None = None
) -> dict[float, tuple[float, float, float]]:
    """For each demand rate a site has, at most the least and at least the
    largest mean its pipeline can have at any depot stock up to s^max
    (above the depot's of `least_stocks`), and at least its largest
    variance-to-mean ratio, 1 + share (VBO_0 - EBO_0) / (lambda_0 T_db +
    EBO_0) by (3.8)-(3.9), share its part of lambda_0."""
    rates = {site.demand_rate for site in params.sites}
    total, time = depot_demand_rate(params), params.transit_time_depot_to_site
    held = _least_stocks(params, least_stocks)[DEPOT]
    depot, top = total * depot_time(params), as_work(held + max_total_stock(params))
    least = total * time + least_backorders(depot, top)
    most = 0.0
    if params.approximation != "metric":
        most = most_relative_excess(depot)
        if least > 0:
            most = min(most, most_variance_excess(depot, top) / least)
    return {
        rate: (rate / total * least, rate * (time + depot_time(params)), 1 + rate / total * most) for rate in rates
    }


def distinct_sites(params: DepotMultiSiteSingleLRUInput) -> int:
    """How many tables `site_tables` computes at one depot stock: one per
    demand rate."""
    return len({site.demand_rate for site in params.sites})


def _site_tables_work(
    params: DepotMultiSiteSingleLRUInput, least_stocks: Mapping[str, int], *, fleet: float, in_decimal: bool
) -> float:
    """The work of the rows of every depot stock's `site_tables`, each
    continued `fleet` levels, the rows below `least_stocks` among them, and
    in doubles of the levels beyond them they read
    (`logistics_optim.tails.levels_beyond`), for the levels `fleet` above
    the rows too."""
    tables = as_work(max_total_stock(params)) + 1
    held = {rate: as_work(stock) for rate, stock in _most_held(params, least_stocks).items()}
    if in_decimal and fleet:
        # `_fleet` computes every site's table up to the largest stock at any of them
        held = dict.fromkeys(held, max(held.values()))
    rows = distinct_sites(params) * (tables * (tables + 1) / 2 + tables * fleet) + tables * sum(held.values())
    if in_decimal:
        return rows * DECIMAL_TABLE_ROW_WORK
    beyond = 0.0
    for rate, (least, mean, ratio) in site_pipeline_bounds(params, least_stocks=least_stocks).items():
        beyond += levels_beyond(mean, ratio, tables + fleet + held[rate], least_mean=least)
        if fleet:
            beyond += levels_beyond(mean, ratio, tables + fleet + held[rate], least_mean=least, from_zero=False)
    return rows * SUMMED_ROW_WORK + tables * beyond * LEVEL_BEYOND_WORK


def work(
    params: DepotMultiSiteSingleLRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> float:
    """An upper bound, up to the constants measured for it, on the
    elementary steps `analytic_efficient_curve(params,
    raised_precision=raised_precision, least_stocks=least_stocks)` takes,
    known without running it.
    For each depot stock s_0 = 0..s^max, every distinct site gets a table of
    s^max - s_0 + 1 rows and the levels beyond them it reads, and Model 2's
    allocation takes at most s^max - s_0 + 2 steps over all the sites, each
    a point of the curve: the square of s^max times the number of sites;
    and `availability_work`. From `least_stocks`, s^max is what is bought,
    and every table also has the rows below them; so with
    `start_at_pipeline_mean`, where it is what is bought above the start."""
    params, least, _ = after_start(params, pipeline_start(params, least_stocks))
    top = as_work(max_total_stock(params))
    sites = len(params.sites)
    site_rows = (top + 1) * (top + 2) / 2
    return finite_or_inf(
        table_work(top + 1 + as_work(least[DEPOT]), pipeline_means(params)[DEPOT], in_decimal=raised_precision)
        + (top + 1) * (CURVE_WORK + sites * SITE_WORK)
        + _site_tables_work(params, least, fleet=0.0, in_decimal=raised_precision)
        + allocation_work(site_rows + top + 1, sites, in_decimal=raised_precision)
        + site_rows * POINT_WORK
        + availability_work(params, in_decimal=raised_precision, least_stocks=least)
    )


def availability_work(
    params: DepotMultiSiteSingleLRUInput, *, in_decimal: bool, least_stocks: Mapping[str, int] | None = None
) -> float:
    """`work`'s share for `systems_down`, nothing without
    `number_of_systems`: the depot's table again, and for each of the at
    most s^max + 1 depot stocks in the curve every site's table again,
    continued N levels further, and for each of its s^max + 1 rows
    `fleet_systems_down_work`."""
    if not params.number_of_systems:
        return 0.0
    least = _least_stocks(params, least_stocks)
    top = as_work(max_total_stock(params))
    sites = len(params.sites)
    fleet = as_work(params.number_of_systems)
    tables = _site_tables_work(params, least, fleet=fleet, in_decimal=in_decimal)
    if in_decimal:
        # a table sites share is continued for each of them
        tables += (sites - distinct_sites(params)) * (top + 1) * fleet * DECIMAL_TABLE_ROW_WORK
    return (
        table_work(top + 1 + as_work(least[DEPOT]), pipeline_means(params)[DEPOT], in_decimal=in_decimal)
        + (top + 1) * sites * SITE_WORK
        + tables
        + (top + 1) * fleet_systems_down_work(sites, params.number_of_systems, in_decimal=in_decimal)
    )
