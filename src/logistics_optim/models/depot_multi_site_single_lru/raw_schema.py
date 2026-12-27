"""Organization-facing input for Model 3, and its resolution into the
model-ready `DepotMultiSiteSingleLRUInput`.

Three sheets: `items` (the one LRU: name, price, repair time at the depot),
`sites` (one row per site, with Model 1's alternative ways of giving a
demand rate) and `settings` (transit times, cost cap, approximation,
fleet size). Each time carries its own unit; `resolve()` converts them all
via `logistics_optim.units`.
"""

from __future__ import annotations

import math
from typing import Annotated, Any, ClassVar

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from logistics_optim.checks import Check
from logistics_optim.input_paths import check_input_paths, complete_path
from logistics_optim.names import refuse_repeated, refuse_reserved
from logistics_optim.pipeline_start import START_DESCRIPTION
from logistics_optim.units import TimeUnit, days

from ..single_site_single_lru.compute import default_max_stock_level
from ..single_site_single_lru.raw_schema import (
    MTBR_CALENDAR_TIME_DESCRIPTION,
    MTBR_HOURS_DESCRIPTION,
    REMOVALS_PER_1000_HOURS_DESCRIPTION,
    SingleSiteSingleLRURawInput,
    demand_rate_columns,
    demand_rate_from_path,
)
from ..single_site_single_lru.schema import REMOVALS_COUNTED
from .schema import (
    DEPOT,
    DEPOT_TURNAROUND_DESCRIPTION,
    TRANSIT_TO_DEPOT_DESCRIPTION,
    TRANSIT_TO_SITE_DESCRIPTION,
    Approximation,
    DepotMultiSiteSingleLRUInput,
)

# settings that Models 3, 5, 6, 10 and 11 describe alike, each among its own columns; a default stays in the class,
# where a type checker looks for it
TransitToDepot = Annotated[float, Field(ge=0, description=f"{TRANSIT_TO_DEPOT_DESCRIPTION} In its _unit.")]
TransitToDepotUnit = Annotated[TimeUnit, Field(description="Time unit of transit_time_site_to_depot.")]
TransitToSite = Annotated[float, Field(ge=0, description=f"{TRANSIT_TO_SITE_DESCRIPTION} In its _unit.")]
TransitToSiteUnit = Annotated[TimeUnit, Field(description="Time unit of transit_time_depot_to_site.")]
FleetSize = Annotated[
    int | None,
    Field(gt=0, description="Fleet size across all sites, for availability targets; if omitted, the sites' added up."),
]


def distinct_site_names(sites: list[Any]) -> list[Any]:
    """A raw input's `sites`, refused where two share a name or one has the depot's."""
    names = [site.site_name for site in sites]
    refuse_repeated(names, "site_name", "sites")
    refuse_reserved(names, "site_name", "site", {DEPOT: "depot"})
    return sites


class ItemRawInput(BaseModel):
    """The one LRU, as a row of the `items` sheet."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(default="item", description="Label used in output tables and plots.")
    unit_price: float = Field(gt=0, description="Price of one spare, the same at the depot and every site.")
    repair_turnaround_time: float = Field(
        gt=0, description=f"{DEPOT_TURNAROUND_DESCRIPTION} In repair_turnaround_time_unit."
    )
    repair_turnaround_time_unit: TimeUnit = Field(default="day", description="Time unit of repair_turnaround_time.")
    quantity_per_system: int = Field(default=1, ge=1, description="Units installed on each system.")
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)


class SiteRawInput(BaseModel):
    """One site, as a row of the `sites` sheet. Its demand rate is given in
    any of the ways Model 1's raw input accepts (`INPUT_PATHS`, the same)."""

    model_config = ConfigDict(allow_inf_nan=False)

    INPUT_PATHS: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = SingleSiteSingleLRURawInput.INPUT_PATHS

    site_name: str = Field(description="Label for this site, used in output tables and plots.")
    demand_rate: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Removals at this site per demand_rate_time_unit, all installed units together, if already known. "
            f"{REMOVALS_COUNTED}"
        ),
    )
    demand_rate_time_unit: TimeUnit = Field(default="day", description="Time unit of demand_rate.")
    operating_hours_per_system: float | None = Field(
        default=None, gt=0, description="Operating hours per system per operating_hours_time_unit."
    )
    operating_hours_time_unit: TimeUnit = Field(default="day", description="Time unit of operating_hours_per_system.")
    mtbr_hours: float | None = Field(default=None, gt=0, description=MTBR_HOURS_DESCRIPTION)
    mtbr_calendar_time: float | None = Field(default=None, gt=0, description=MTBR_CALENDAR_TIME_DESCRIPTION)
    mtbr_calendar_time_unit: TimeUnit = Field(default="day", description="Time unit of mtbr_calendar_time.")
    removals_per_1000_hours: float | None = Field(
        default=None, gt=0, description=REMOVALS_PER_1000_HOURS_DESCRIPTION
    )
    number_of_systems: int | None = Field(default=None, gt=0, description="Systems operating from this site.")

    @model_validator(mode="after")
    def _check_input_paths(self) -> SiteRawInput:
        check_input_paths(self)
        return self

    def as_model_1(self) -> SingleSiteSingleLRURawInput:
        """This site's demand-rate columns as Model 1's raw input (`demand_rate_columns`)."""
        return demand_rate_columns(self, self.site_name)

    def path_checks(self) -> list[Check]:
        """Model 1's record of which path gave the demand rate, under the site's name."""
        return self.as_model_1().path_checks()


class DepotMultiSiteSingleLRURawInput(BaseModel):
    """Raw organization input for Model 3."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[ItemRawInput] = Field(min_length=1, max_length=1)
    sites: Annotated[list[SiteRawInput], AfterValidator(distinct_site_names)] = Field(min_length=1)
    transit_time_site_to_depot: TransitToDepot
    transit_time_site_to_depot_unit: TransitToDepotUnit = "day"
    transit_time_depot_to_site: TransitToSite
    transit_time_depot_to_site_unit: TransitToSiteUnit = "day"
    cost_cap: float | None = Field(
        default=None,
        gt=0,
        description="C^max; if omitted, the cost of enough spares to cover all pipelines with a wide margin.",
    )
    approximation: Approximation = Field(
        default="vari-metric",
        description="vari-metric (negative binomial site pipelines when the depot holds stock) or metric (Poisson).",
    )
    number_of_systems: FleetSize = None

    @field_validator("approximation", mode="before")
    @classmethod
    def _approximation_in_any_case(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value


def resolve(raw: DepotMultiSiteSingleLRURawInput) -> DepotMultiSiteSingleLRUInput:
    """Derive the model-ready input with every rate and time in days. If
    omitted, `cost_cap` is the cost of Model 1's default horizon for the
    whole fleet's pipeline with no stock at the depot, and
    `number_of_systems` the sites' added up when each site gives one."""
    (item,) = raw.items
    rates = [demand_rate_from_path(site.as_model_1(), complete_path(site, "demand_rate")) for site in raw.sites]
    repair_turnaround_time = days(item.repair_turnaround_time, item.repair_turnaround_time_unit)
    to_depot = days(raw.transit_time_site_to_depot, raw.transit_time_site_to_depot_unit)
    to_site = days(raw.transit_time_depot_to_site, raw.transit_time_depot_to_site_unit)

    fleet_pipeline = math.fsum(rates) * (to_site + to_depot + repair_turnaround_time)
    if not math.isfinite(fleet_pipeline):
        raise ValueError(
            f"{item.item_name}: the sites' demand rates times the transit and repair times are not a finite "
            "number once converted to a common time unit"
        )
    cost_cap = raw.cost_cap
    if cost_cap is None:
        cost_cap = item.unit_price * default_max_stock_level(fleet_pipeline)
    number_of_systems = raw.number_of_systems
    if number_of_systems is None and all(site.number_of_systems is not None for site in raw.sites):
        number_of_systems = sum(site.number_of_systems for site in raw.sites)

    return DepotMultiSiteSingleLRUInput(
        item_name=item.item_name,
        unit_price=item.unit_price,
        repair_turnaround_time=repair_turnaround_time,
        transit_time_site_to_depot=to_depot,
        transit_time_depot_to_site=to_site,
        sites=[
            {"site_name": site.site_name, "demand_rate": rate} for site, rate in zip(raw.sites, rates, strict=True)
        ],
        cost_cap=cost_cap,
        approximation=raw.approximation,
        number_of_systems=number_of_systems,
        start_at_pipeline_mean=item.start_at_pipeline_mean,
    )
