"""Each model's places that hold stock, with the mean number of units in the pipeline of each."""

from collections.abc import Callable
from typing import NamedTuple

from pydantic import BaseModel


class Place(NamedTuple):
    """One stock of an item: its column of the table, the mean of its
    pipeline, its price and the existing quantity."""

    item: str
    column: str
    mean: float
    price: float
    held: int = 0


def of_one_item(p: BaseModel) -> list[Place]:
    return [Place(p.item_name, "", p.demand_rate * p.repair_turnaround_time, p.unit_price)]


def of_items(p: BaseModel) -> list[Place]:
    return [
        Place(i.item_name, f"stock_level_{i.item_name}", i.demand_rate * i.repair_turnaround_time, i.unit_price, i.existing_quantity)
        for i in p.items
    ]


def lru_repair_time(row: BaseModel) -> str:
    """The name of an LRU's repair time, which is another one in a model with SRUs."""
    with_srus = "repair_turnaround_time_sru_in_stock"
    return with_srus if with_srus in type(row).model_fields else "repair_turnaround_time"


def _lru_means(p: BaseModel, item: BaseModel) -> dict[str, float]:
    at_depot = p.transit_time_site_to_depot + getattr(item, lru_repair_time(item))
    means = {"depot": sum(site.demand_rate for site in item.sites) * at_depot}
    return means | {site.site_name: site.demand_rate * p.transit_time_depot_to_site for site in item.sites}


def of_one_lru_at_sites(p: BaseModel) -> list[Place]:
    prices = {"depot": getattr(p, "depot_unit_price", None) or p.unit_price}
    prices |= {site.site_name: getattr(site, "unit_price", prices["depot"]) for site in p.sites}
    places = [Place(p.item_name, f"stock_level_{at}", mean, prices[at]) for at, mean in _lru_means(p, p).items()]
    return places + of_srus(p)


def of_srus(p: BaseModel) -> list[Place]:
    return [
        Place(p.item_name, f"stock_level_{s.sru_name}", s.demand_rate * s.repair_turnaround_time, s.unit_price)
        for s in getattr(p, "srus", [])
    ]


def of_an_lru_and_its_srus(p: BaseModel) -> list[Place]:
    in_repair = sum(sru.demand_rate for sru in p.srus) * p.repair_turnaround_time_sru_in_stock
    return [Place(p.item_name, f"stock_level_{p.item_name}", in_repair, p.unit_price), *of_srus(p)]


def of_lrus_at_sites(p: BaseModel) -> list[Place]:
    places = []
    for item in p.items:
        name, held = item.item_name, item.existing_quantity
        places += [
            Place(name, f"stock_level_{name}_{at}", mean, item.unit_price, held[at])
            for at, mean in _lru_means(p, item).items()
        ]
        places += [
            Place(name, f"stock_level_{name}_{s.sru_name}", s.demand_rate * s.repair_turnaround_time, s.unit_price, held[s.sru_name])
            for s in getattr(item, "srus", [])
        ]
    return places


def of_an_operating_program(p: BaseModel) -> list[Place]:
    """The means after a long time of the same hours every day, the only program these tests use."""
    (period,) = p.operating_program
    places = []
    for i in p.items:
        demand = i.removals_per_operating_hour * i.quantity_per_system * period.operating_hours_per_day
        at_site, away = (1 - i.depot_repair_share) * i.site_repair_turnaround_time, i.depot_repair_share * (i.order_and_shipping_time + i.depot_repair_and_transit_time)
        places.append(Place(i.item_name, f"stock_level_{i.item_name}", demand * (at_site + away), i.unit_price))
    return places


PLACES: dict[str, Callable[[BaseModel], list[Place]]] = {
    "single_site_single_lru": of_one_item,
    "single_site_multi_lru": of_items,
    "depot_multi_site_single_lru": of_one_lru_at_sites,
    "single_site_single_lru_multi_sru": of_an_lru_and_its_srus,
    "depot_multi_site_single_lru_multi_sru": of_one_lru_at_sites,
    "depot_multi_site_single_lru_lateral": of_one_lru_at_sites,
    "single_site_multi_lru_aircraft_availability": of_items,
    "depot_single_site_multi_lru_operating_program": of_an_operating_program,
    "depot_multi_site_multi_lru": of_lrus_at_sites,
    "depot_multi_site_multi_lru_multi_sru": of_lrus_at_sites,
}
