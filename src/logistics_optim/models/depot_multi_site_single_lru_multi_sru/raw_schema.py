"""Organization-facing input for Model 5, and its resolution into the
model-ready `DepotMultiSiteSingleLRUMultiSRUInput`.

Four sheets: `items` (the one LRU: name, price, repair time at the depot),
`sites` (Model 3's: one row per site, with Model 1's alternative ways of
giving a demand rate, and the price of a spare there), `srus` (Model
4's: one row per SRU, its demand rate given directly or as its share of
the LRU's) and `settings` (transit times, the price of a spare LRU at
the depot, cost cap, fleet size). A price left blank at the depot or at a
site is the item's `unit_price`. Each time carries its own unit;
`resolve()` converts them all via `logistics_optim.units`.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator
from pydantic_core import PydanticCustomError

from logistics_optim.input_paths import complete_path
from logistics_optim.names import refuse_repeated, refuse_reserved
from logistics_optim.pipeline_start import START_DESCRIPTION
from logistics_optim.units import TimeUnit, days

from ..depot_multi_site_single_lru.raw_schema import SiteRawInput as _Model3SiteRawInput
from ..depot_multi_site_single_lru.schema import (
    DEPOT,
    TRANSIT_TO_DEPOT_DESCRIPTION,
    TRANSIT_TO_SITE_DESCRIPTION,
)
from ..single_site_single_lru.compute import default_max_stock_level
from ..single_site_single_lru.raw_schema import demand_rate_from_path
from ..single_site_single_lru_multi_sru.raw_schema import (
    SRURawInput as _Model4SRURawInput,
)
from .schema import (
    DEPOT_LRU_REPAIR_DESCRIPTION,
    DepotMultiSiteSingleLRUMultiSRUInput,
)


class ItemRawInput(BaseModel):
    """The one LRU, as a row of the `items` sheet."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(default="item", description="Label used in output tables and plots.")
    unit_price: float = Field(
        gt=0,
        description=(
            "Price of one spare LRU, at the depot and at every site, except where depot_unit_price on settings or a "
            "site's unit_price gives another."
        ),
    )
    repair_turnaround_time_sru_in_stock: float = Field(
        ge=0,
        description=f"{DEPOT_LRU_REPAIR_DESCRIPTION} In repair_turnaround_time_sru_in_stock_unit; may be 0.",
    )
    repair_turnaround_time_sru_in_stock_unit: TimeUnit = Field(
        default="day", description="Time unit of repair_turnaround_time_sru_in_stock."
    )
    quantity_per_system: int = Field(default=1, ge=1, description="Units installed on each system.")
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)


class SiteRawInput(_Model3SiteRawInput):
    """One site, as a row of the `sites` sheet: Model 3's, with the price of
    a spare LRU held there."""

    unit_price: float | None = Field(
        default=None, gt=0, description="Price of one spare LRU held at this site; if omitted, the item's unit_price."
    )


class SRURawInput(_Model4SRURawInput):
    """One SRU, as a row of the `srus` sheet: Model 4's, with the LRU's
    demand rate, which a share is of, being the sites' added up."""

    share_of_lru_removals: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description=(
            "Fraction of the LRU's removals in which this SRU is the one to replace; the LRU's rate is the sites' added up."
        ),
    )


class DepotMultiSiteSingleLRUMultiSRURawInput(BaseModel):
    """Raw organization input for Model 5."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[ItemRawInput] = Field(min_length=1, max_length=1)
    sites: list[SiteRawInput] = Field(min_length=1)
    srus: list[SRURawInput] = Field(min_length=1)
    transit_time_site_to_depot: float = Field(
        ge=0, description=f"{TRANSIT_TO_DEPOT_DESCRIPTION} In its _unit."
    )
    transit_time_site_to_depot_unit: TimeUnit = Field(
        default="day", description="Time unit of transit_time_site_to_depot."
    )
    transit_time_depot_to_site: float = Field(
        ge=0, description=f"{TRANSIT_TO_SITE_DESCRIPTION} In its _unit."
    )
    transit_time_depot_to_site_unit: TimeUnit = Field(
        default="day", description="Time unit of transit_time_depot_to_site."
    )
    depot_unit_price: float | None = Field(
        default=None, gt=0, description="Price of one spare LRU held at the depot; if omitted, the item's unit_price."
    )
    cost_cap: float | None = Field(
        default=None,
        gt=0,
        description=(
            "C^max; if omitted, the cost of enough spare LRUs, at the dearest place, to cover all pipelines with "
            "no stock."
        ),
    )
    number_of_systems: int | None = Field(
        default=None,
        gt=0,
        description="Fleet size across all sites, for availability targets; if omitted, the sites' added up.",
    )

    @field_validator("sites")
    @classmethod
    def _site_names(cls, sites: list[SiteRawInput]) -> list[SiteRawInput]:
        names = [site.site_name for site in sites]
        refuse_repeated(names, "site_name", "sites")
        refuse_reserved(names, "site_name", "site", {DEPOT: "depot"})
        return sites

    @field_validator("srus")
    @classmethod
    def _sru_names(cls, srus: list[SRURawInput], info: ValidationInfo) -> list[SRURawInput]:
        names = [sru.sru_name for sru in srus]
        refuse_repeated(names, "sru_name", "SRUs")
        refuse_reserved(names, "sru_name", "SRU", {DEPOT: "depot"})
        sites = info.data.get("sites")
        shared = sorted(set(names) & {site.site_name for site in sites or []})
        if shared:
            raise PydanticCustomError(
                "sru_named_as_site", "no SRU may have a site's name; shared: {names}", {"names": ", ".join(shared)}
            )
        return srus


def resolve(raw: DepotMultiSiteSingleLRUMultiSRURawInput) -> DepotMultiSiteSingleLRUMultiSRUInput:
    """Derive the model-ready input with every rate and time in days. A price
    of a spare LRU left blank at the depot or at a site is the item's
    `unit_price`. An SRU's share is of the sites' demand rates added up. If
    omitted, `cost_cap` is the cost of Model 1's default horizon of spare LRUs
    for the whole fleet's pipeline with no stock anywhere, each at the dearest
    price of a spare LRU, and `number_of_systems` the sites' added up when each
    site gives one."""
    (item,) = raw.items
    site_rates = [demand_rate_from_path(site.as_model_1(), complete_path(site, "demand_rate")) for site in raw.sites]
    lru_rate = math.fsum(site_rates)
    sru_rates = [sru.demand_rate_per_day(complete_path(sru, "demand_rate"), lru_rate) for sru in raw.srus]
    sru_times = [days(sru.repair_turnaround_time, sru.repair_turnaround_time_unit) for sru in raw.srus]
    repair_time = days(item.repair_turnaround_time_sru_in_stock, item.repair_turnaround_time_sru_in_stock_unit)
    to_depot = days(raw.transit_time_site_to_depot, raw.transit_time_site_to_depot_unit)
    to_site = days(raw.transit_time_depot_to_site, raw.transit_time_depot_to_site_unit)

    fleet_pipeline = lru_rate * (to_site + to_depot + repair_time) + math.fsum(
        rate * time for rate, time in zip(sru_rates, sru_times, strict=True)
    )
    if not math.isfinite(fleet_pipeline):
        raise ValueError(
            f"{item.item_name}: the demand rates times the transit and repair times are not a finite number once "
            "converted to a common time unit"
        )
    depot_unit_price = item.unit_price if raw.depot_unit_price is None else raw.depot_unit_price
    site_unit_prices = [item.unit_price if site.unit_price is None else site.unit_price for site in raw.sites]
    cost_cap = raw.cost_cap
    if cost_cap is None:
        cost_cap = max(depot_unit_price, *site_unit_prices) * default_max_stock_level(fleet_pipeline)
    number_of_systems = raw.number_of_systems
    if number_of_systems is None and all(site.number_of_systems is not None for site in raw.sites):
        number_of_systems = sum(site.number_of_systems for site in raw.sites)

    return DepotMultiSiteSingleLRUMultiSRUInput(
        item_name=item.item_name,
        depot_unit_price=depot_unit_price,
        repair_turnaround_time_sru_in_stock=repair_time,
        transit_time_site_to_depot=to_depot,
        transit_time_depot_to_site=to_site,
        sites=[
            {"site_name": site.site_name, "demand_rate": rate, "unit_price": unit_price}
            for site, rate, unit_price in zip(raw.sites, site_rates, site_unit_prices, strict=True)
        ],
        srus=[
            {"sru_name": sru.sru_name, "demand_rate": rate, "repair_turnaround_time": time, "unit_price": sru.unit_price}
            for sru, rate, time in zip(raw.srus, sru_rates, sru_times, strict=True)
        ],
        cost_cap=cost_cap,
        number_of_systems=number_of_systems,
        start_at_pipeline_mean=item.start_at_pipeline_mean,
    )
