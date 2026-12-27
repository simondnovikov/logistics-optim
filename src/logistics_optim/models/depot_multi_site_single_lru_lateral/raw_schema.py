"""Organization-facing input for Model 6, and its resolution into the
model-ready `DepotMultiSiteSingleLRULateralInput`.

Model 3's three sheets: `items` (the one LRU), `sites` (one row per site,
with Model 1's alternative ways of giving a demand rate) and `settings`
(transit times, now with the lateral transit time between sites, cost
cap, fleet size), without Model 3's `approximation`: the source's bounds
are VARI-METRIC's. Each time carries its own unit; `resolve()` converts
them all to days via `logistics_optim.units` and Model 3's `resolve()`.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from logistics_optim.names import refuse_reserved
from logistics_optim.units import TimeUnit, days

from ..depot_multi_site_single_lru.raw_schema import (
    DepotMultiSiteSingleLRURawInput,
    FleetSize,
    ItemRawInput,
    SiteRawInput,
    TransitToDepot,
    TransitToDepotUnit,
    TransitToSite,
    TransitToSiteUnit,
    distinct_site_names,
)
from ..depot_multi_site_single_lru.raw_schema import resolve as resolve_model_3
from .schema import (
    LATERAL_TRANSIT_DESCRIPTION,
    POOLED,
    DepotMultiSiteSingleLRULateralInput,
)

# not used in this module, but can be imported from it
# isort: off
from logistics_optim.names import refuse_repeated  # noqa: F401
from ..depot_multi_site_single_lru.schema import DEPOT, TRANSIT_TO_DEPOT_DESCRIPTION, TRANSIT_TO_SITE_DESCRIPTION  # noqa: F401
# isort: on


def _none_named_pooled(sites: list[SiteRawInput]) -> list[SiteRawInput]:
    refuse_reserved([site.site_name for site in sites], "site_name", "site", {POOLED: "pooled system"})
    return sites


class DepotMultiSiteSingleLRULateralRawInput(BaseModel):
    """Raw organization input for Model 6."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[ItemRawInput] = Field(min_length=1, max_length=1)
    sites: Annotated[
        list[SiteRawInput], AfterValidator(distinct_site_names), AfterValidator(_none_named_pooled)
    ] = Field(min_length=2)
    transit_time_site_to_depot: TransitToDepot
    transit_time_site_to_depot_unit: TransitToDepotUnit = "day"
    transit_time_depot_to_site: TransitToSite
    transit_time_depot_to_site_unit: TransitToSiteUnit = "day"
    lateral_transit_time: float = Field(
        ge=0, description=f"{LATERAL_TRANSIT_DESCRIPTION} In its _unit."
    )
    lateral_transit_time_unit: TimeUnit = Field(default="day", description="Time unit of lateral_transit_time.")
    cost_cap: float | None = Field(
        default=None,
        gt=0,
        description="C^max; if omitted, the cost of enough spares to cover all pipelines with a wide margin.",
    )
    number_of_systems: FleetSize = None

    def as_model_3(self) -> DepotMultiSiteSingleLRURawInput:
        """The same depot and sites with no lateral supply: Model 3's raw input."""
        return DepotMultiSiteSingleLRURawInput(
            **self.model_dump(exclude={"items", "sites", "lateral_transit_time", "lateral_transit_time_unit"}),
            items=self.items,
            sites=self.sites,
        )


def resolve(raw: DepotMultiSiteSingleLRULateralRawInput) -> DepotMultiSiteSingleLRULateralInput:
    """Model 3's `resolve()` of the same input (every time in days, every
    rate per day, and its defaults for `cost_cap` and `number_of_systems`),
    with the lateral transit time in days."""
    model_3 = resolve_model_3(raw.as_model_3())
    return DepotMultiSiteSingleLRULateralInput(
        **model_3.model_dump(exclude={"approximation", "sites"}),
        sites=model_3.sites,
        lateral_transit_time=days(raw.lateral_transit_time, raw.lateral_transit_time_unit),
    )
