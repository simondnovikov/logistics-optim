"""Model 5: the depot's demand rate and time, the mean pipelines, where the stocks start, and what the cost cap leaves
for the sites' spares.

Reference: Svanberg, Section 5.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from ...pipeline_start import ItemStart, PipelineStart, starting_stocks
from ...precision import check_pipelines_computable, rounded_sum
from ..depot_multi_site_single_lru.compute import COST_CAP_TOLERANCE
from ..depot_multi_site_single_lru.schema import DEPOT
from ..single_site_multi_lru.compute import least_levels
from ..single_site_single_lru_multi_sru.schema import SingleSiteSingleLRUMultiSRUInput
from .schema import DepotMultiSiteSingleLRUMultiSRUInput

DEPOT_STOCK = f"stock_level_{DEPOT}"


def lru_demand_rate(params: DepotMultiSiteSingleLRUMultiSRUInput) -> float:
    """lambda_00: the sites' demand rates added up, infinite beyond a double."""
    return rounded_sum([site.demand_rate for site in params.sites])


def depot_time(params: DepotMultiSiteSingleLRUMultiSRUInput) -> float:
    """T_00: transit from a site to the depot, then repair."""
    return params.transit_time_site_to_depot + params.repair_turnaround_time_sru_in_stock


def _least_stocks(params: DepotMultiSiteSingleLRUMultiSRUInput, least_stocks: Mapping[str, int] | None) -> dict[str, int]:
    """The least stock of the LRU at the depot and at each site, and of each SRU, by name."""
    places = [DEPOT, *(site.site_name for site in params.sites), *(sru.sru_name for sru in params.srus)]
    return least_levels(least_stocks, places)


def pipeline_start(
    params: DepotMultiSiteSingleLRUMultiSRUInput, least_stocks: Mapping[str, int] | None = None
) -> PipelineStart:
    """Where the curve starts (`logistics_optim.pipeline_start`), by `depot`,
    site and SRU name, with `least_stocks` already there: the depot's pipeline is
    the units on their way to it or being repaired, with no wait for an SRU,
    and a site's those on their way to it, with no wait at the depot."""
    held = _least_stocks(params, least_stocks)
    time = params.transit_time_depot_to_site
    means = {DEPOT: lru_demand_rate(params) * depot_time(params)}
    means |= {site.site_name: site.demand_rate * time for site in params.sites}
    means |= {sru.sru_name: sru.demand_rate * sru.repair_turnaround_time for sru in params.srus}
    prices = {DEPOT: params.depot_unit_price} | {site.site_name: site.unit_price for site in params.sites}
    prices |= {sru.sru_name: sru.unit_price for sru in params.srus}
    return starting_stocks(
        [ItemStart(params.item_name, on=params.start_at_pipeline_mean, means=means, unit_prices=prices, held=held)],
        params.cost_cap,
    )


def _of_srus(params: DepotMultiSiteSingleLRUMultiSRUInput, least: Mapping[str, int]) -> dict[str, int]:
    return {sru.sru_name: least[sru.sru_name] for sru in params.srus}


def workshop_input(params: DepotMultiSiteSingleLRUMultiSRUInput) -> SingleSiteSingleLRUMultiSRUInput:
    """The depot's workshop as Model 4's input, for Steps 1 and 2: the LRU,
    named like the depot, with its price at the depot c_00 and T_00 as its
    repair time, the SRUs and the cost cap, under METRIC."""
    return SingleSiteSingleLRUMultiSRUInput(
        item_name=DEPOT,
        unit_price=params.depot_unit_price,
        repair_turnaround_time_sru_in_stock=depot_time(params),
        srus=params.srus,
        cost_cap=params.cost_cap,
        approximation="metric",
    )


def _sites_budget(
    params: DepotMultiSiteSingleLRUMultiSRUInput, depot_solution: Mapping, least: Mapping[str, int]
) -> float:
    depot_cost = params.depot_unit_price * (depot_solution[DEPOT_STOCK] - least[DEPOT])
    return params.cost_cap - _sru_cost(params, depot_solution, least) - depot_cost


def _most_site_spares(params: DepotMultiSiteSingleLRUMultiSRUInput, budget: float) -> int:
    return max(site_spares_within(params, budget).values())


def pipeline_means(params: DepotMultiSiteSingleLRUMultiSRUInput) -> dict[str, float]:
    """The largest mean of each pipeline the computation tabulates: the
    LRU's at the depot with no SRU stock (5.2), each SRU's (5.1), and each
    site's with no stock at the depot either (5.3)."""
    lam_00 = lru_demand_rate(params)
    srus = {sru.sru_name: sru.demand_rate * sru.repair_turnaround_time for sru in params.srus}
    depot = lam_00 * depot_time(params) + math.fsum(srus.values())
    sites = {
        site.site_name: site.demand_rate * (params.transit_time_depot_to_site + depot / lam_00)
        for site in params.sites
    }
    return {DEPOT: depot} | srus | sites


def check_computable(params: DepotMultiSiteSingleLRUMultiSRUInput, *, raised_precision: bool = False) -> None:
    """`ValueError` if no table can be computed for this input: some
    pipeline's mean is not a finite double or, with `raised_precision`, is
    beyond what `DECIMAL_DIGITS`-digit arithmetic resolves
    (`check_pipelines_computable`)."""
    check_pipelines_computable(pipeline_means(params), raised_precision=raised_precision)


def raised_precision_needed(params: DepotMultiSiteSingleLRUMultiSRUInput, *, raised_precision: bool = False) -> bool:
    """Whether the computation runs in `DECIMAL_DIGITS`-digit arithmetic:
    only when asked, as in Model 3."""
    return raised_precision


def _sru_cost(params: DepotMultiSiteSingleLRUMultiSRUInput, row: Mapping, least: Mapping[str, int]) -> float:
    # as Model 4's sru_steps adds it up, so that the LRU spares left over are the same
    return math.fsum(
        sru.unit_price * (int(row[f"stock_level_{sru.sru_name}"]) - least[sru.sru_name]) for sru in params.srus
    )


def cost_cap_allowance(params: DepotMultiSiteSingleLRUMultiSRUInput) -> float:
    """How far over `cost_cap` a solution may cost and still be within it:
    `COST_CAP_TOLERANCE` spares of the cheapest kind at the depot, as Model
    4 allows on `workshop_input`."""
    return COST_CAP_TOLERANCE * min(params.depot_unit_price, *(sru.unit_price for sru in params.srus))


def site_spares_within(params: DepotMultiSiteSingleLRUMultiSRUInput, budget: float) -> dict[str, int]:
    """For each site, the most spare LRUs there alone that `budget` pays
    for, with `cost_cap_allowance`; none when it pays for none."""
    allowance = cost_cap_allowance(params)
    return {site.site_name: max(math.floor((budget + allowance) / site.unit_price), 0) for site in params.sites}


def _one_lru_price(params: DepotMultiSiteSingleLRUMultiSRUInput) -> bool:
    return len({params.depot_unit_price, *(site.unit_price for site in params.sites)}) == 1
