"""What several of Model 10's test files use."""


import pandas as pd
from direct_sums import negative_binomial_pmf, poisson_pmf, tail_moments

from logistics_optim.models.depot_multi_site_multi_lru import (
    DemandRateRawInput,
    DepotMultiSiteMultiLRUInput,
    DepotMultiSiteMultiLRURawInput,
    ItemRawInput,
    LRUItem,
    SiteRawInput,
)
from logistics_optim.models.depot_multi_site_single_lru import Site

PLACES = ("depot", "n", "s")


def lru(name: str, rates: tuple[float, ...], *, unit_price: float, max_stock_level: int, repair_turnaround_time: float = 3.0) -> LRUItem:
    return LRUItem(
        item_name=name,
        unit_price=unit_price,
        repair_turnaround_time=repair_turnaround_time,
        sites=[Site(site_name=site, demand_rate=rate) for site, rate in zip(("n", "s"), rates, strict=True)],
        max_stock_level=max_stock_level,
    )


def small(**update) -> DepotMultiSiteMultiLRUInput:
    values = {
        "items": [
            lru("pump", (0.5, 0.3), unit_price=1.0, max_stock_level=6),
            lru("radar", (0.2, 0.4), unit_price=1.7, max_stock_level=5, repair_turnaround_time=2.0),
        ],
        "transit_time_site_to_depot": 1.0,
        "transit_time_depot_to_site": 0.5,
        "cost_cap": 1000.0,
    }
    return DepotMultiSiteMultiLRUInput(**values | update)


# --- the source's expected backorders, from its definitions, by the tests' own probabilities ---


def direct_backorders(params: DepotMultiSiteMultiLRUInput, item: LRUItem, stock: tuple[int, ...]) -> float:
    """The LRU's expected backorders at the sites with this stock at the depot and each site."""
    total_rate = sum(site.demand_rate for site in item.sites)
    depot_mean = total_rate * (params.transit_time_site_to_depot + item.repair_turnaround_time)
    _, ebo_0, vbo_0 = tail_moments(lambda k: poisson_pmf(depot_mean, k), stock[0], 120)
    total = 0.0
    for site, site_stock in zip(item.sites, stock[1:], strict=True):
        share = site.demand_rate / total_rate
        in_transit = site.demand_rate * params.transit_time_depot_to_site
        mean = in_transit + share * ebo_0
        # the depot's backorders split to the site binomially
        ratio = (in_transit + share * (1 - share) * ebo_0 + share**2 * vbo_0) / mean
        if params.approximation == "metric" or stock[0] == 0:
            total += tail_moments(lambda k, mean=mean: poisson_pmf(mean, k), site_stock, 120)[1]
        else:
            total += tail_moments(lambda k, mean=mean, ratio=ratio: negative_binomial_pmf(mean, ratio, k), site_stock, 120)[1]
    return total


def stocks_at(row: pd.Series, name: str, places: tuple[str, ...] = PLACES) -> tuple[int, ...]:
    return tuple(int(row[f"stock_level_{name}_{place}"]) for place in places)


# --- the raw input ---


def raw_input(items: list[dict], demand_rates: list[tuple] = (), **update) -> DepotMultiSiteMultiLRURawInput:
    values = {
        "items": [ItemRawInput(**{"unit_price": 10.0, "repair_turnaround_time": 5.0} | item) for item in items],
        "sites": [
            SiteRawInput(site_name="n", number_of_systems=10, operating_hours_per_system=6.0),
            SiteRawInput(site_name="s", number_of_systems=4, operating_hours_per_system=21.0, operating_hours_time_unit="week"),
        ],
        "demand_rates": [DemandRateRawInput(item_name=i, site_name=b, demand_rate=r, demand_rate_time_unit=u) for i, b, r, u in demand_rates],
        "transit_time_site_to_depot": 12.0,
        "transit_time_site_to_depot_unit": "hour",
        "transit_time_depot_to_site": 1.0,
    }
    return DepotMultiSiteMultiLRURawInput(**values | update)
