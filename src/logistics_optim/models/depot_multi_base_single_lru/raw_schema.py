"""Organization-facing input for Model 3, and its resolution into the
model-ready `DepotMultiBaseSingleLRUInput`.

Three sheets: `items` (the one LRU: name, cost, repair time at the depot),
`bases` (one row per base, with Model 1's alternative ways of giving an
arrival rate) and `settings` (transport times, cost cap, approximation,
fleet size). Each time carries its own unit; `resolve()` converts them all
via `logistics_optim.units`.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from logistics_optim.checks import Check
from logistics_optim.input_paths import check_input_paths, complete_path
from logistics_optim.names import refuse_repeated, refuse_reserved
from logistics_optim.units import TimeUnit, days

from ..single_base_single_lru.compute import default_max_stock_level
from ..single_base_single_lru.raw_schema import (
    MTBR_CALENDAR_TIME_DESCRIPTION,
    MTBR_HOURS_DESCRIPTION,
    REMOVALS_PER_1000_HOURS_DESCRIPTION,
    SingleBaseSingleLRURawInput,
    arrival_rate_columns,
    arrival_rate_from_path,
)
from .schema import DEPOT, Approximation, DepotMultiBaseSingleLRUInput


class ItemRawInput(BaseModel):
    """The one LRU, as a row of the `items` sheet."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(default="item", description="Label used in output tables and plots.")
    unit_cost: float = Field(gt=0, description="Cost per spare unit, the same at the depot and every base.")
    mean_repair_time: float = Field(
        gt=0, description="Expected repair time per unit at the depot workshop, in mean_repair_time_unit."
    )
    mean_repair_time_unit: TimeUnit = Field(default="day", description="Time unit of mean_repair_time.")
    quantity_per_system: int = Field(default=1, ge=1, description="Units installed on each system (QPA).")


class BaseRawInput(BaseModel):
    """One base, as a row of the `bases` sheet. Its arrival rate is given in
    any of the ways Model 1's raw input accepts (`INPUT_PATHS`, the same)."""

    model_config = ConfigDict(allow_inf_nan=False)

    INPUT_PATHS: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = SingleBaseSingleLRURawInput.INPUT_PATHS

    base_name: str = Field(description="Label for this base, used in output tables and plots.")
    arrival_rate: float | None = Field(
        default=None, gt=0, description="Defect arrivals at this base per arrival_rate_time_unit, if already known."
    )
    arrival_rate_time_unit: TimeUnit = Field(default="day", description="Time unit of arrival_rate.")
    utilization_per_system: float | None = Field(
        default=None, gt=0, description="Operating/flight hours per system per utilization_time_unit."
    )
    utilization_time_unit: TimeUnit = Field(default="day", description="Time unit of utilization_per_system.")
    mtbr_hours: float | None = Field(default=None, gt=0, description=MTBR_HOURS_DESCRIPTION)
    mtbr_calendar_time: float | None = Field(default=None, gt=0, description=MTBR_CALENDAR_TIME_DESCRIPTION)
    mtbr_calendar_time_unit: TimeUnit = Field(default="day", description="Time unit of mtbr_calendar_time.")
    removals_per_1000_hours: float | None = Field(
        default=None, gt=0, description=REMOVALS_PER_1000_HOURS_DESCRIPTION
    )
    number_of_systems: int | None = Field(default=None, gt=0, description="Systems operating from this base.")

    @model_validator(mode="after")
    def _check_input_paths(self) -> BaseRawInput:
        check_input_paths(self)
        return self

    def as_model_1(self, quantity_per_system: int) -> SingleBaseSingleLRURawInput:
        """This base's arrival-rate columns as Model 1's raw input
        (`arrival_rate_columns`), with the item's `quantity_per_system`."""
        return arrival_rate_columns(self, self.base_name, quantity_per_system=quantity_per_system)

    def path_checks(self, quantity_per_system: int) -> list[Check]:
        """Model 1's record of which path gave the arrival rate, under the base's name."""
        return self.as_model_1(quantity_per_system).path_checks()


class DepotMultiBaseSingleLRURawInput(BaseModel):
    """Raw organization input for Model 3."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[ItemRawInput] = Field(min_length=1, max_length=1)
    bases: list[BaseRawInput] = Field(min_length=1)
    transport_time_base_to_depot: float = Field(
        ge=0, description="Time to send a defect unit from a base to the depot, in its _unit."
    )
    transport_time_base_to_depot_unit: TimeUnit = Field(
        default="day", description="Time unit of transport_time_base_to_depot."
    )
    transport_time_depot_to_base: float = Field(
        ge=0, description="Time to send a functioning unit from the depot to a base, in its _unit."
    )
    transport_time_depot_to_base_unit: TimeUnit = Field(
        default="day", description="Time unit of transport_time_depot_to_base."
    )
    cost_cap: float | None = Field(
        default=None,
        gt=0,
        description="C^max; if omitted, the cost of enough spares to cover all pipelines with a wide margin.",
    )
    approximation: Approximation = Field(
        default="vari-metric",
        description="vari-metric (negative binomial base pipelines when the depot holds stock) or metric (Poisson).",
    )
    number_of_systems: int | None = Field(
        default=None,
        gt=0,
        description="Fleet size across all bases, for availability targets; if omitted, the bases' added up.",
    )

    @field_validator("approximation", mode="before")
    @classmethod
    def _approximation_in_any_case(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("bases")
    @classmethod
    def _base_names(cls, bases: list[BaseRawInput]) -> list[BaseRawInput]:
        names = [base.base_name for base in bases]
        refuse_repeated(names, "base_name", "bases")
        refuse_reserved(names, "base_name", "base", {DEPOT: "depot"})
        return bases


def base_rates(raw: BaseModel) -> list[float]:
    """Each base's arrival rate per day, from its first complete path, with
    the item's `quantity_per_system` on every system of every base (Models
    3, 5 and 6)."""
    (item,) = raw.items
    return [
        arrival_rate_from_path(base.as_model_1(item.quantity_per_system), complete_path(base, "arrival_rate"))
        for base in raw.bases
    ]


def base_path_checks(raw: BaseModel) -> list[Check]:
    """Each base's `path_checks`, with the item's `quantity_per_system`
    (Models 3, 5 and 6)."""
    (item,) = raw.items
    return [check for base in raw.bases for check in base.path_checks(item.quantity_per_system)]


def resolve(raw: DepotMultiBaseSingleLRURawInput) -> DepotMultiBaseSingleLRUInput:
    """Derive the model-ready input with every rate and time in days. If
    omitted, `cost_cap` is the cost of Model 1's default horizon for the
    whole fleet's pipeline with no stock at the depot, and
    `number_of_systems` the bases' added up when each base gives one."""
    (item,) = raw.items
    rates = base_rates(raw)
    mean_repair_time = days(item.mean_repair_time, item.mean_repair_time_unit)
    to_depot = days(raw.transport_time_base_to_depot, raw.transport_time_base_to_depot_unit)
    to_base = days(raw.transport_time_depot_to_base, raw.transport_time_depot_to_base_unit)

    fleet_pipeline = math.fsum(rates) * (to_base + to_depot + mean_repair_time)
    if not math.isfinite(fleet_pipeline):
        raise ValueError(
            f"{item.item_name}: the bases' arrival rates times the transport and repair times are not a finite "
            "number once converted to a common time unit"
        )
    cost_cap = raw.cost_cap
    if cost_cap is None:
        cost_cap = item.unit_cost * default_max_stock_level(fleet_pipeline)
    number_of_systems = raw.number_of_systems
    if number_of_systems is None and all(base.number_of_systems is not None for base in raw.bases):
        number_of_systems = sum(base.number_of_systems for base in raw.bases)

    return DepotMultiBaseSingleLRUInput(
        item_name=item.item_name,
        unit_cost=item.unit_cost,
        mean_repair_time=mean_repair_time,
        transport_time_base_to_depot=to_depot,
        transport_time_depot_to_base=to_base,
        bases=[
            {"base_name": base.base_name, "arrival_rate": rate} for base, rate in zip(raw.bases, rates, strict=True)
        ],
        cost_cap=cost_cap,
        approximation=raw.approximation,
        number_of_systems=number_of_systems,
    )
