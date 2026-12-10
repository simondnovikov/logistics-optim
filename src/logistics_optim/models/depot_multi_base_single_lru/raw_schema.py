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
from collections import Counter
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

from logistics_optim.checks import Check
from logistics_optim.input_paths import check_input_paths, complete_path
from logistics_optim.units import TimeUnit, convert_duration

from ..single_base_single_lru.compute import default_max_stock_level
from ..single_base_single_lru.raw_schema import (
    SingleBaseSingleLRURawInput,
    arrival_rate_from_path,
)
from .schema import DEPOT, Approximation, DepotMultiBaseSingleLRUInput

_RESOLUTION_TIME_UNIT: TimeUnit = "day"

# a base's columns that Model 1's raw input has too, with the same meaning
_ARRIVAL_RATE_FIELDS = (
    "arrival_rate",
    "arrival_rate_time_unit",
    "utilization_per_system",
    "utilization_time_unit",
    "mtbr_hours",
    "mtbr_calendar_time",
    "mtbr_calendar_time_unit",
    "removals_per_1000_hours",
    "number_of_systems",
)


class ItemRawInput(BaseModel):
    """The one LRU, as a row of the `items` sheet."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(default="item", description="Label used in output tables and plots.")
    unit_cost: float = Field(gt=0, description="Cost per spare unit, the same at the depot and every base.")
    mean_repair_time: float = Field(
        gt=0, description="Expected repair time per unit at the depot workshop, in mean_repair_time_unit."
    )
    mean_repair_time_unit: TimeUnit = Field(default="day", description="Time unit of mean_repair_time.")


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
    mtbr_hours: float | None = Field(
        default=None,
        gt=0,
        description="Mean time between removals, in operating hours (not calendar time: see mtbr_calendar_time).",
    )
    mtbr_calendar_time: float | None = Field(
        default=None,
        gt=0,
        description="Mean calendar time between removals on one system, in mtbr_calendar_time_unit.",
    )
    mtbr_calendar_time_unit: TimeUnit = Field(default="day", description="Time unit of mtbr_calendar_time.")
    removals_per_1000_hours: float | None = Field(
        default=None, gt=0, description="Removals per 1,000 operating hours: 1000 / mtbr_hours."
    )
    number_of_systems: int | None = Field(default=None, gt=0, description="Systems operating from this base.")

    @model_validator(mode="after")
    def _check_input_paths(self) -> BaseRawInput:
        check_input_paths(self)
        return self

    def as_model_1(self) -> SingleBaseSingleLRURawInput:
        """This base's arrival-rate columns as Model 1's raw input (its
        repair time and cost are placeholders, not used)."""
        return SingleBaseSingleLRURawInput(
            **self.model_dump(include=set(_ARRIVAL_RATE_FIELDS)),
            mean_repair_time=1.0,
            unit_cost=1.0,
            item_name=self.base_name,
        )

    def path_checks(self) -> list[Check]:
        """Model 1's record of which path gave the arrival rate, under the base's name."""
        return self.as_model_1().path_checks()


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
        counts = Counter(base.base_name for base in bases)
        repeated = sorted(name for name, count in counts.items() if count > 1)
        if repeated:
            raise PydanticCustomError(
                "repeated_base_name",
                "base_name must differ between bases; repeated: {names}",
                {"names": ", ".join(repeated)},
            )
        if DEPOT in counts:
            raise PydanticCustomError(
                "reserved_base_name", "no base may be named {name}, the depot's name", {"name": DEPOT}
            )
        return bases


def _days(value: float, unit: TimeUnit) -> float:
    return convert_duration(value, from_unit=unit, to_unit=_RESOLUTION_TIME_UNIT)


def resolve(raw: DepotMultiBaseSingleLRURawInput) -> DepotMultiBaseSingleLRUInput:
    """Derive the model-ready input with every rate and time in days. If
    omitted, `cost_cap` is the cost of Model 1's default horizon for the
    whole fleet's pipeline with no stock at the depot, and
    `number_of_systems` the bases' added up when each base gives one."""
    (item,) = raw.items
    rates = [arrival_rate_from_path(base.as_model_1(), complete_path(base, "arrival_rate")) for base in raw.bases]
    mean_repair_time = _days(item.mean_repair_time, item.mean_repair_time_unit)
    to_depot = _days(raw.transport_time_base_to_depot, raw.transport_time_base_to_depot_unit)
    to_base = _days(raw.transport_time_depot_to_base, raw.transport_time_depot_to_base_unit)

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
