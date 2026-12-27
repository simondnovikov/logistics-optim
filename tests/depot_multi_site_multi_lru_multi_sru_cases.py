"""What several of Model 11's test files use."""

import math

import pandas as pd
import pytest

from logistics_optim.eligibility import check_eligibility, read_frames
from logistics_optim.models.depot_multi_site_multi_lru_multi_sru import (
    EXAMPLE,
    SPEC,
    DepotMultiSiteMultiLRUMultiSRUInput,
    LRUItem,
)
from logistics_optim.models.depot_multi_site_single_lru import Site
from logistics_optim.models.single_site_single_lru_multi_sru.schema import SRU
from logistics_optim.tabular import TabularInputError

SITES = ("n", "s")


def lru(
    name: str,
    rates: tuple[float, ...],
    srus: list[tuple[str, float, float, float]],
    *,
    unit_price: float,
    max_item_cost: float,
    repair_turnaround_time_sru_in_stock: float = 1.0,
) -> LRUItem:
    """An LRU family by hand; each SRU is (name, demand rate, repair time, price)."""
    return LRUItem(
        item_name=name,
        unit_price=unit_price,
        repair_turnaround_time_sru_in_stock=repair_turnaround_time_sru_in_stock,
        sites=[Site(site_name=site, demand_rate=rate) for site, rate in zip(SITES, rates, strict=True)],
        srus=[SRU(sru_name=s, demand_rate=r, repair_turnaround_time=t, unit_price=c) for s, r, t, c in srus],
        max_item_cost=max_item_cost,
    )


def small(**update) -> DepotMultiSiteMultiLRUMultiSRUInput:
    values = {
        "items": [
            lru("pump", (0.5, 0.3), [("valve", 0.5, 2.0, 0.4), ("seal", 0.3, 1.0, 0.3)], unit_price=1.0, max_item_cost=6.0),
            lru("radar", (0.2, 0.4), [("board", 0.6, 3.0, 0.5)], unit_price=1.7, max_item_cost=7.0, repair_turnaround_time_sru_in_stock=0.5),
        ],
        "transit_time_site_to_depot": 1.0,
        "transit_time_depot_to_site": 0.5,
        "cost_cap": 13.0,
    }
    return DepotMultiSiteMultiLRUMultiSRUInput(**values | update)


def places(item: LRUItem) -> list[str]:
    return ["depot", *(site.site_name for site in item.sites), *(sru.sru_name for sru in item.srus)]


def stocks_at(row: pd.Series, item: LRUItem) -> tuple[int, ...]:
    return tuple(int(row[f"stock_level_{item.item_name}_{place}"]) for place in places(item))


# --- the source's expected backorders, (5.1)-(5.3), by this file's own Poisson probabilities ---


def poisson_backorders(mean: float, stock: int) -> float:
    """E[(X - s)+] for a Poisson X, summed term by term."""
    terms = range(stock + 1, stock + int(mean + 30 * math.sqrt(mean) + 60))
    return math.fsum((k - stock) * math.exp(k * math.log(mean) - mean - math.lgamma(k + 1)) for k in terms)


def direct_backorders(params: DepotMultiSiteMultiLRUMultiSRUInput, item: LRUItem, stock: tuple[int, ...]) -> float:
    """The family's expected backorders at the sites with this stock at the depot, each site and of each SRU."""
    depot, *rest = stock
    site_stock, sru_stock = rest[: len(item.sites)], rest[len(item.sites) :]
    rate = sum(site.demand_rate for site in item.sites)
    # (5.1): each SRU's pipeline; (5.2): the LRUs in repair at the depot
    srus = sum(poisson_backorders(sru.demand_rate * sru.repair_turnaround_time, s) for sru, s in zip(item.srus, sru_stock, strict=True))
    depot_mean = rate * (params.transit_time_site_to_depot + item.repair_turnaround_time_sru_in_stock) + srus
    ebo_00 = poisson_backorders(depot_mean, depot)
    # (5.3): each site's pipeline
    return sum(
        poisson_backorders(site.demand_rate * (params.transit_time_depot_to_site + ebo_00 / rate), s)
        for site, s in zip(item.sites, site_stock, strict=True)
    )


def spent(table: pd.DataFrame, item: LRUItem) -> pd.Series:
    """The cost of the family's stock at each row."""
    prices = {"depot": item.unit_price} | {site.site_name: item.unit_price for site in item.sites}
    prices |= {sru.sru_name: sru.unit_price for sru in item.srus}
    return sum(table[f"stock_level_{item.item_name}_{place}"] * price for place, price in prices.items())


def frames(**sheets: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return SPEC.tabular.to_frames(EXAMPLE) | sheets


def problems(given: dict[str, pd.DataFrame]) -> list[tuple]:
    with pytest.raises(TabularInputError) as caught:
        read_frames(SPEC, given)
    return [(p.sheet, p.row, p.column, p.kind, p.message) for p in caught.value.problems]


def eligibility(given: dict[str, pd.DataFrame]):
    (result,) = [result for result in check_eligibility(given) if result.model.name == SPEC.name]
    return result
