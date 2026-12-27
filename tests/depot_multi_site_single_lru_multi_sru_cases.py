"""What several of Model 5's test files use: its measures summed term by term."""

import itertools
import math

import pandas as pd

from logistics_optim.models.depot_multi_site_single_lru_multi_sru import (
    DepotMultiSiteSingleLRUMultiSRUInput,
    Site,
)
from logistics_optim.models.single_site_single_lru_multi_sru import SRU


def poisson_pmf(mean: float, k: int) -> float:
    if mean == 0:
        return float(k == 0)
    return math.exp(k * math.log(mean) - mean - math.lgamma(k + 1))


def poisson_ebo(mean: float, s: int) -> float:
    """E[(X - s)+] for a Poisson X, summed term by term up to far beyond its mean."""
    return sum((k - s) * poisson_pmf(mean, k) for k in range(s + 1, s + math.ceil(mean + 30 * math.sqrt(mean)) + 100))


def small(
    *,
    lru_cost: float = 1.0,
    site_costs: tuple[float, float] | None = None,
    b_cost: float = 2.0,
    cost_cap: float = 8.0,
    repair_time: float = 0.5,
    to_depot: float = 0.5,
    to_site: float = 0.5,
) -> DepotMultiSiteSingleLRUMultiSRUInput:
    """`lru_cost` at the depot, and at the sites unless `site_costs` gives theirs."""
    n_cost, s_cost = site_costs or (lru_cost, lru_cost)
    return DepotMultiSiteSingleLRUMultiSRUInput(
        depot_unit_price=lru_cost,
        repair_turnaround_time_sru_in_stock=repair_time,
        transit_time_site_to_depot=to_depot,
        transit_time_depot_to_site=to_site,
        sites=[
            Site(site_name="n", demand_rate=1.0, unit_price=n_cost),
            Site(site_name="s", demand_rate=0.5, unit_price=s_cost),
        ],
        srus=[
            SRU(sru_name="a", demand_rate=0.5, repair_turnaround_time=2.0, unit_price=1.0),
            SRU(sru_name="b", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=b_cost),
        ],
        cost_cap=cost_cap,
    )


Stock = tuple[tuple[int, ...], int, tuple[int, ...]]


def stock_of(row: pd.Series, params: DepotMultiSiteSingleLRUMultiSRUInput) -> Stock:
    """(SRU stocks, depot stock, site stocks) of a result row."""
    return (
        tuple(int(row[f"stock_level_{sru.sru_name}"]) for sru in params.srus),
        int(row["stock_level_depot"]),
        tuple(int(row[f"stock_level_{site.site_name}"]) for site in params.sites),
    )


def direct_depot_ebo(params: DepotMultiSiteSingleLRUMultiSRUInput, srus: tuple[int, ...], depot: int) -> float:
    """EBO_00 from (5.1)-(5.2): Poisson SRU and depot pipelines, summed directly."""
    sru_ebo = sum(poisson_ebo(sru.demand_rate * sru.repair_turnaround_time, s) for sru, s in zip(params.srus, srus, strict=True))
    lam_00 = sum(site.demand_rate for site in params.sites)
    t_00 = params.transit_time_site_to_depot + params.repair_turnaround_time_sru_in_stock
    return poisson_ebo(lam_00 * t_00 + sru_ebo, depot)


def direct_ebo(params: DepotMultiSiteSingleLRUMultiSRUInput, stock: Stock) -> float:
    """F(s), the sites' EBO_0j added up, each a Poisson pipeline with mean (5.3)."""
    srus, depot, sites = stock
    depot_ebo = direct_depot_ebo(params, srus, depot)
    lam_00 = sum(site.demand_rate for site in params.sites)
    return sum(
        poisson_ebo(site.demand_rate * (params.transit_time_depot_to_site + depot_ebo / lam_00), s)
        for site, s in zip(params.sites, sites, strict=True)
    )


def cost_of(params: DepotMultiSiteSingleLRUMultiSRUInput, stock: Stock) -> float:
    srus, depot, sites = stock
    return (
        sum(sru.unit_price * s for sru, s in zip(params.srus, srus, strict=True))
        + params.depot_unit_price * depot
        + sum(site.unit_price * s for site, s in zip(params.sites, sites, strict=True))
    )


def all_points(params: DepotMultiSiteSingleLRUMultiSRUInput) -> dict[Stock, tuple[float, float]]:
    """Every stock of the SRUs, the depot and the sites within the cost cap: (cost, F)."""
    points = {}
    sru_ranges = [range(math.floor(params.cost_cap / sru.unit_price) + 1) for sru in params.srus]
    for srus in itertools.product(*sru_ranges):
        sru_cost = sum(sru.unit_price * s for sru, s in zip(params.srus, srus, strict=True))
        if sru_cost > params.cost_cap:
            continue
        left = params.cost_cap - sru_cost
        prices = [params.depot_unit_price, *(site.unit_price for site in params.sites)]
        for lru in itertools.product(*(range(math.floor(left / price) + 1) for price in prices)):
            stock = (srus, lru[0], lru[1:])
            if cost_of(params, stock) <= params.cost_cap:
                points[stock] = (cost_of(params, stock), direct_ebo(params, stock))
    return points


def on_southwest_boundary(points: list[tuple[float, float]], x: float, y: float) -> bool:
    """(x, y) lies on the southwestern boundary of the convex hull of
    `points`: no dearer than the cheapest lowest point, no other point at
    its cost lower, and on or below every segment between a point to its
    left and one to its right."""
    lowest = min(py for _, py in points)
    end = min(px for px, py in points if py == lowest)
    if x > end or any(px == x and py < y - 1e-12 for px, py in points):
        return False
    return all(
        y <= ly + (ry - ly) * (x - lx) / (rx - lx) + 1e-12
        for lx, ly in points
        if lx < x
        for rx, ry in points
        if rx > x
    )


def direct_systems_down(params: DepotMultiSiteSingleLRUMultiSRUInput, stock: Stock, fleet: int, terms: int = 60) -> float:
    """E[min(B, N)], B the sites' backorders added up, each site's Poisson
    pipeline with mean (5.3) and the sites independent, by direct summation
    over every combination of the sites' pipelines up to `terms`."""
    srus, depot, sites = stock
    depot_ebo = direct_depot_ebo(params, srus, depot)
    lam_00 = sum(site.demand_rate for site in params.sites)
    means = [site.demand_rate * (params.transit_time_depot_to_site + depot_ebo / lam_00) for site in params.sites]
    total = 0.0
    for xs in itertools.product(range(terms), repeat=len(means)):
        backorders = sum(max(x - s, 0) for x, s in zip(xs, sites, strict=True))
        total += min(backorders, fleet) * math.prod(poisson_pmf(m, x) for m, x in zip(means, xs, strict=True))
    return total
