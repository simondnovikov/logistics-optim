"""Model 3: the depot's demand rate and time, the mean pipelines, where the stocks start, and how many spares the cost
cap buys.

Reference: Svanberg, Section 3.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from ...pipeline_start import ItemStart, PipelineStart, no_start, starting_stocks
from ...precision import check_pipelines_computable, rounded_sum
from ..single_site_multi_lru.compute import least_levels
from .schema import DEPOT, DepotMultiSiteSingleLRUInput

DEPOT_STOCK = f"stock_level_{DEPOT}"


# in spares: a cost cap within this of k spares' cost buys k (0.3 / 0.1 is 2.9999999999999996 in doubles)
COST_CAP_TOLERANCE = 1e-9


def max_total_stock(params: DepotMultiSiteSingleLRUInput) -> int:
    """s^max: the largest number of spares, depot and sites together, that
    costs at most `cost_cap`, allowing `COST_CAP_TOLERANCE` spares. From
    least stocks it is the most that can be bought above them."""
    return math.floor(params.cost_cap / params.unit_price + COST_CAP_TOLERANCE)


def pipeline_start(
    params: DepotMultiSiteSingleLRUInput, least_stocks: Mapping[str, int] | None = None
) -> PipelineStart:
    """Where the curve starts (`logistics_optim.pipeline_start`), by `depot`
    and site name, with `least_stocks` already there: a site's pipeline is the
    units on their way to it, with no wait at the depot."""
    held = _least_stocks(params, least_stocks)
    if not params.start_at_pipeline_mean:
        return no_start({params.item_name: held})
    means = {DEPOT: pipeline_means(params)[DEPOT]} | {
        site.site_name: site.demand_rate * params.transit_time_depot_to_site for site in params.sites
    }
    return starting_stocks(
        [
            ItemStart(
                params.item_name,
                on=True,
                means=means,
                unit_prices=dict.fromkeys(means, params.unit_price),
                held=held,
            )
        ],
        params.cost_cap,
    )


def _least_stocks(params: DepotMultiSiteSingleLRUInput, least_stocks: Mapping[str, int] | None) -> dict[str, int]:
    """The least stock at the depot and at each site, by name."""
    return least_levels(least_stocks, [DEPOT, *(site.site_name for site in params.sites)])


def _most_held(params: DepotMultiSiteSingleLRUInput, least: Mapping[str, int]) -> dict[float, int]:
    """By demand rate, the largest least stock of the sites that have it: they share one table."""
    held: dict[float, int] = {}
    for site in params.sites:
        held[site.demand_rate] = max(held.get(site.demand_rate, 0), least[site.site_name])
    return held


def depot_demand_rate(params: DepotMultiSiteSingleLRUInput) -> float:
    """lambda_0: the sites' demand rates added up, infinite beyond a double."""
    return rounded_sum([site.demand_rate for site in params.sites])


def depot_time(params: DepotMultiSiteSingleLRUInput) -> float:
    """T_0: transit from a site to the depot, then repair (3.1)."""
    return params.transit_time_site_to_depot + params.repair_turnaround_time


def pipeline_means(params: DepotMultiSiteSingleLRUInput) -> dict[str, float]:
    """The largest mean of each pipeline the computation tabulates: the
    depot's (3.1), and each site's with no stock at the depot (3.13)."""
    t_0 = depot_time(params)
    means = {DEPOT: depot_demand_rate(params) * t_0}
    for site in params.sites:
        means[site.site_name] = site.demand_rate * (params.transit_time_depot_to_site + t_0)
    return means


def check_computable(params: DepotMultiSiteSingleLRUInput, *, raised_precision: bool = False) -> None:
    """`ValueError` if no table can be computed for this input: some
    pipeline's mean is not a finite double or, with `raised_precision`, is
    beyond what `DECIMAL_DIGITS`-digit arithmetic resolves
    (`check_pipelines_computable`)."""
    check_pipelines_computable(pipeline_means(params), raised_precision=raised_precision)


def raised_precision_needed(params: DepotMultiSiteSingleLRUInput, *, raised_precision: bool = False) -> bool:
    """Whether the computation runs in `DECIMAL_DIGITS`-digit arithmetic:
    only when asked. Doubles compute every row from the definitions, which
    keep their relative precision at any mean and any stock."""
    return raised_precision
