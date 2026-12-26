from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ...names import check_unique
from ...pipeline_start import START_DESCRIPTION
from ..depot_multi_site_single_lru.schema import DEPOT
from ..single_site_single_lru.schema import REMOVALS_COUNTED

Approximation = Literal["vari-metric", "metric"]

# the three resupply times
SITE_TURNAROUND_DESCRIPTION = (
    "Time from the removal of a unit that the site repairs to its return to the site's shelf. Every wait in between is in "
    "it: the model adds none."
)
ORDER_AND_SHIPPING_DESCRIPTION = (
    "Time from the site's order, placed when a unit is removed, to the arrival of a unit that the depot has in stock. "
    "Leave out the wait while the depot has none: the model adds it."
)
DEPOT_REPAIR_AND_TRANSIT_DESCRIPTION = (
    "Time from the removal of a unit that the depot repairs to the depot's shelf, its way to the depot included. The way "
    "back is order_and_shipping_time, and the model adds the site's wait while the depot has none."
)


class LRUItem(BaseModel):
    """One LRU type, every time in whole days (Slay et al. 1996, Section 3.4)."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(description="Label for this LRU, used in output tables and plots.")
    unit_price: float = Field(gt=0, description="Price of one spare, the same at the depot and the site.")
    removals_per_operating_hour: float = Field(
        gt=0,
        description="Expected removals of one installed unit (not of one system) per operating hour (FF); a "
        f"system's are quantity_per_system times as many. {REMOVALS_COUNTED}",
    )
    quantity_per_system: int = Field(default=1, ge=1, description="Units installed on each system.")
    depot_repair_share: float = Field(
        ge=0, le=1, description="Share of removed units that the site cannot repair and sends to the depot (NRTS in the source)."
    )
    site_repair_turnaround_time: int = Field(ge=0, description=f"{SITE_TURNAROUND_DESCRIPTION} In days (BRT).")
    order_and_shipping_time: int = Field(ge=0, description=f"{ORDER_AND_SHIPPING_DESCRIPTION} In days (OST).")
    depot_repair_and_transit_time: int = Field(
        ge=0, description=f"{DEPOT_REPAIR_AND_TRANSIT_DESCRIPTION} In days (DRT)."
    )
    max_stock_level: int = Field(ge=0, description="Highest total stock (depot and site) to tabulate this item up to.")
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)


class OperatingPeriod(BaseModel):
    """From `from_day` until the next period's first day, the fleet operates
    `operating_hours_per_day` hours every day. The period from day 0 also
    covers every day before it (the steady state of routine operation)."""

    model_config = ConfigDict(allow_inf_nan=False)

    from_day: int = Field(ge=0, description="First day of the period.")
    operating_hours_per_day: float = Field(
        ge=0, description="The whole fleet's operating hours on each day of the period."
    )


class DepotSingleSiteMultiLRUOperatingProgramInput(BaseModel):
    """Inputs for Model 9: a depot and one site, several LRUs, demand driven
    by an operating program that changes from day to day, evaluated at the end
    of one day (Slay et al. 1996, Chapters 3 and 4)."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[LRUItem] = Field(min_length=1)
    operating_program: list[OperatingPeriod] = Field(min_length=1)
    evaluation_day: int = Field(ge=0, description="The day T at whose end backorders and availability are computed.")
    number_of_systems: int = Field(gt=0, description="Fleet size (NAC).")
    cost_cap: float = Field(gt=0, description="The shopping list stops at the first spare taking its cost to this.")
    approximation: Approximation = Field(
        default="vari-metric",
        description=(
            "Distribution of the site's pipeline: vari-metric (negative binomial with the pipeline's mean and "
            "variance when the depot holds stock, Poisson when it does not) or metric (Poisson throughout)."
        ),
    )

    @field_validator("items")
    @classmethod
    def _item_names(cls, items: list[LRUItem]) -> list[LRUItem]:
        names = [item.item_name for item in items]
        check_unique(names, "item_name", "items")
        for name, other in shared_stock_columns(names).items():
            raise ValueError(shared_column_message(name, other))
        return items

    @field_validator("operating_program")
    @classmethod
    def _periods_from_day_0(cls, periods: list[OperatingPeriod]) -> list[OperatingPeriod]:
        days = [period.from_day for period in periods]
        if days != sorted(set(days)) or days[0] != 0:
            raise ValueError("the periods' from_day must start at 0 and increase")
        return periods

    @model_validator(mode="after")
    def _finite_demand(self) -> DepotSingleSiteMultiLRUOperatingProgramInput:
        hours = max(period.operating_hours_per_day for period in self.operating_program)
        for item in self.items:
            if not math.isfinite(hours * item.removals_per_operating_hour * item.quantity_per_system):
                raise ValueError(f"{item.item_name}: its removals per day are not a finite number")
        return self


def depot_stock_column(item_name: str) -> str:
    """The column of how many of an item's spares are at the depot."""
    return f"stock_level_{item_name}_{DEPOT}"


def shared_stock_columns(item_names: Iterable[str]) -> dict[str, str]:
    """The items whose own stock column is also the depot's of another
    item, with that other one: `radar_depot`, and `radar`."""
    names = set(item_names)
    return {f"{name}_{DEPOT}": name for name in sorted(names) if f"{name}_{DEPOT}" in names}


def shared_column_message(item_name: str, other: str) -> str:
    return (
        f"{item_name} and {other} at the {DEPOT} would share the result's column {depot_stock_column(other)}; "
        "rename one of the items"
    )
