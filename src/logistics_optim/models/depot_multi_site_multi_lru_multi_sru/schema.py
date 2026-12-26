from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ...names import check_unique
from ...pipeline_start import START_DESCRIPTION
from ..depot_multi_site_multi_lru.schema import (
    SiteStock,
    Stock,
    check_site_stocks,
    stock_at_sites,
    stock_column,
)
from ..depot_multi_site_single_lru.schema import (
    DEPOT,
    TRANSIT_TO_DEPOT_DESCRIPTION,
    TRANSIT_TO_SITE_DESCRIPTION,
    Site,
)
from ..depot_multi_site_single_lru_multi_sru.schema import DEPOT_LRU_REPAIR_DESCRIPTION
from ..single_site_single_lru_multi_sru.schema import SRU


class SRUStock(BaseModel):
    """The spares of one SRU held at the depot."""

    model_config = ConfigDict(allow_inf_nan=False)

    sru_name: str = Field(description="The SRU, one of the LRU's `srus`.")
    existing_quantity: int = Field(ge=0, description="Spares of the SRU already owned.")


class LRUItem(BaseModel):
    """One LRU family: an LRU type, its repair and price, where it is
    removed, and its own SRUs."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(description="Label for this LRU, used in output tables and plots.")
    unit_price: float = Field(gt=0, description="Price of one spare LRU, the same at the depot and every site.")
    repair_turnaround_time_sru_in_stock: float = Field(
        ge=0,
        description=f"{DEPOT_LRU_REPAIR_DESCRIPTION} (T_rep.)",
    )
    sites: list[Site] = Field(
        min_length=1, description="The demand rate of this LRU at each site; the same sites for every LRU."
    )
    srus: list[SRU] = Field(min_length=1, description="This LRU's SRUs: every removed one needs exactly one of them replaced.")
    max_item_cost: float = Field(
        gt=0, description="The most to spend on this LRU and its SRUs, at the depot and the sites together."
    )
    depot_existing_quantity: int = Field(
        default=0, ge=0, description="Spares of this LRU already owned at the depot; the table starts there."
    )
    site_stocks: list[SiteStock] = Field(
        default_factory=list, description="The same at the sites; a site not listed holds none."
    )
    sru_stocks: list[SRUStock] = Field(
        default_factory=list, description="The spares of its SRUs already owned; an SRU not listed has none."
    )
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)

    @property
    def existing_quantity(self) -> dict[str, int]:
        """The spares already owned: the LRU's at the depot and at each
        site, and each SRU's, by name."""
        given = {row.sru_name: row.existing_quantity for row in self.sru_stocks}
        srus = {sru.sru_name: given.get(sru.sru_name, 0) for sru in self.srus}
        return {DEPOT: self.depot_existing_quantity} | stock_at_sites(self.sites, self.site_stocks) | srus

    @model_validator(mode="after")
    def _stocks_have_a_place(self) -> LRUItem:
        check_site_stocks(self.item_name, self.sites, self.site_stocks)
        names = [row.sru_name for row in self.sru_stocks]
        check_unique(names, "sru_name", f"the sru_stocks of {self.item_name}")
        unknown = set(names) - {sru.sru_name for sru in self.srus}
        if unknown:
            raise ValueError(f"{self.item_name}: its sru_stocks name {', '.join(sorted(unknown))}, not among its srus")
        return self


class DepotMultiSiteMultiLRUMultiSRUInput(BaseModel):
    """Inputs for Model 11: a central depot with the only workshop and
    stock of every LRU and of its SRUs, several sites with local stock of
    the LRUs, several LRU families sharing one budget (Svanberg, Section
    5.1). Each family alone is Model 5's input. All times are in the time
    unit of the demand rates."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[LRUItem] = Field(min_length=2)
    transit_time_site_to_depot: float = Field(
        ge=0, description=f"{TRANSIT_TO_DEPOT_DESCRIPTION} The same for every LRU (T_bd)."
    )
    transit_time_depot_to_site: float = Field(
        ge=0, description=f"{TRANSIT_TO_SITE_DESCRIPTION} The same for every LRU (T_db)."
    )
    cost_cap: float = Field(gt=0, description="C^max: no row of the table costs more than this.")
    number_of_systems: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Fleet size across all sites, which the availability column takes to carry one unit of each LRU per "
            "system. Not used by the allocation; with it, the table has that column."
        ),
    )

    @field_validator("items")
    @classmethod
    def _names(cls, items: list[LRUItem]) -> list[LRUItem]:
        check_unique([item.item_name for item in items], "item_name", "items")
        sites = [site.site_name for site in items[0].sites]
        check_unique(sites, "site_name", "sites")
        if DEPOT in sites:
            raise ValueError(f"no site may be named {DEPOT!r}, the name of the depot's columns")
        for item in items:
            if [site.site_name for site in item.sites] != sites:
                raise ValueError(f"{item.item_name}: its sites must be those of {items[0].item_name}, in the same order")
        srus = [sru.sru_name for item in items for sru in item.srus]
        check_unique(srus, "sru_name", "the SRUs of every LRU")
        if DEPOT in srus:
            raise ValueError(f"no SRU may be named {DEPOT!r}, the name of the depot's columns")
        for item in items:
            for sru in item.srus:
                if sru.sru_name in sites:
                    raise ValueError(f"{item.item_name}: its SRU {sru.sru_name} has a site's name")
        for stock, other in shared_stock_columns(stock_places(items)).items():
            raise ValueError(shared_column_message(stock, other, srus))
        return items

    @model_validator(mode="after")
    def _finite_number_of_spares(self) -> DepotMultiSiteMultiLRUMultiSRUInput:
        for item in self.items:
            cap = min(self.cost_cap, item.max_item_cost)
            if not all(
                math.isfinite(cap / price) for price in (item.unit_price, *(sru.unit_price for sru in item.srus))
            ):
                raise ValueError(
                    f"{item.item_name}: its cost cap, the least of cost_cap and its max_item_cost, over the price of a "
                    "spare of it or of one of its SRUs is not a finite number"
                )
        return self


def stock_places(items: Iterable[LRUItem]) -> dict[str, list[str]]:
    """Each LRU's places in the result's stock columns: the depot, every
    site and each of its SRUs."""
    return {
        item.item_name: [DEPOT, *(site.site_name for site in item.sites), *(sru.sru_name for sru in item.srus)]
        for item in items
    }


def shared_stock_columns(places: Mapping[str, Iterable[str]]) -> dict[Stock, Stock]:
    """The stocks, (LRU, place), whose `stock_column` is also an earlier
    LRU's, with that one: LRU `a_b` at `c`, and `a` at `b_c`. A place is
    the depot, a site or an SRU."""
    seen: dict[str, Stock] = {}
    shared = {}
    for item_name, item_places in places.items():
        for place in item_places:
            column = stock_column(item_name, place)
            other = seen.setdefault(column, (item_name, place))
            if other[0] != item_name:
                shared[item_name, place] = other
    return shared


def shared_column_message(stock: Stock, other: Stock, sru_names: Iterable[str]) -> str:
    srus = set(sru_names)

    def named(item_name: str, place: str) -> str:
        return f"{item_name}'s SRU {place}" if place in srus else f"{item_name} at {place}"

    return (
        f"{named(*stock)} and {named(*other)} would share the result's column {stock_column(*stock)}; rename the "
        "LRU, the site or the SRU"
    )
