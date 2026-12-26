"""Organization-facing input for Model 9, and its resolution into the
model-ready `DepotSingleSiteMultiLRUOperatingProgramInput`.

Three sheets: `items` (one row per LRU: price, removals per operating hour
in either of two ways, quantity per system, depot repair share, the three resupply
times each with its own unit), `operating_program` (one row per period of
constant daily operating hours, from day 0) and `settings` (the evaluation
day, fleet size, cost cap, approximation).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, ClassVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import InitErrorDetails, PydanticCustomError

from logistics_optim.checks import Check
from logistics_optim.input_paths import (
    PATHS_AGREE_WITHIN,
    check_input_paths,
    complete_path,
    complete_paths,
)
from logistics_optim.names import default_cost_cap, refuse_repeated
from logistics_optim.pipeline_start import START_DESCRIPTION
from logistics_optim.units import TimeUnit, convert_duration

from ..single_site_single_lru.compute import default_max_stock_level
from ..single_site_single_lru.raw_schema import NOT_MTBF
from ..single_site_single_lru.schema import REMOVALS_COUNTED
from .compute import ProgramHours, largest_pipeline_mean
from .schema import (
    DEPOT_REPAIR_AND_TRANSIT_DESCRIPTION,
    ORDER_AND_SHIPPING_DESCRIPTION,
    SITE_TURNAROUND_DESCRIPTION,
    Approximation,
    DepotSingleSiteMultiLRUOperatingProgramInput,
    LRUItem,
    OperatingPeriod,
    shared_column_message,
    shared_stock_columns,
)

# a time within this many days of a whole number of days is that number
WHOLE_DAY_TOLERANCE = 1e-9

_TIMES = ("site_repair_turnaround_time", "order_and_shipping_time", "depot_repair_and_transit_time")


def whole_days(value: float, unit: TimeUnit) -> int | None:
    """`value` in `unit` as a whole number of days, or None if it is not one
    (or too many days for a double)."""
    days = convert_duration(value, from_unit=unit, to_unit="day")
    if not math.isfinite(days):
        return None
    nearest = round(days)
    return int(nearest) if abs(days - nearest) <= WHOLE_DAY_TOLERANCE * max(1.0, days) else None


class ItemRawInput(BaseModel):
    """One LRU, as a row of the `items` sheet. Its removals per operating
    hour are given in either of two ways (`INPUT_PATHS`), with column names
    Models 1 to 7, 10 and 11 also use: here per installed unit, there per system, all
    units together, so at a `quantity_per_system` above 1 they differ."""

    model_config = ConfigDict(allow_inf_nan=False)

    INPUT_PATHS: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = {
        "removals_per_operating_hour": {
            "mtbr": ("mtbr_hours",),
            "removal_rate": ("removals_per_1000_hours",),
        }
    }

    item_name: str = Field(description="Label used in output tables and plots.")
    unit_price: float = Field(gt=0, description="Price of one spare, the same at the depot and the site.")
    mtbr_hours: float | None = Field(
        default=None,
        gt=0,
        description="Mean time between removals (MTBR) of one installed unit (not of one system), in operating hours: a "
        f"system's removals of the item are quantity_per_system times as many. {REMOVALS_COUNTED} {NOT_MTBF}",
    )
    removals_per_1000_hours: float | None = Field(
        default=None,
        gt=0,
        description="Removals of one installed unit (not of one system) per 1,000 operating hours: 1000 / mtbr_hours; "
        f"a system's are quantity_per_system times as many. {REMOVALS_COUNTED}",
    )
    quantity_per_system: int = Field(default=1, ge=1, description="Units installed on each system.")
    depot_repair_share: float = Field(
        ge=0, le=1, description="Share of removed units that the site cannot repair and sends to the depot, from 0 to 1."
    )
    site_repair_turnaround_time: float = Field(
        ge=0, description=f"{SITE_TURNAROUND_DESCRIPTION} In site_repair_turnaround_time_unit."
    )
    site_repair_turnaround_time_unit: TimeUnit = Field(
        default="day", description="Time unit of site_repair_turnaround_time."
    )
    order_and_shipping_time: float = Field(
        ge=0, description=f"{ORDER_AND_SHIPPING_DESCRIPTION} In order_and_shipping_time_unit."
    )
    order_and_shipping_time_unit: TimeUnit = Field(default="day", description="Time unit of order_and_shipping_time.")
    depot_repair_and_transit_time: float = Field(
        ge=0, description=f"{DEPOT_REPAIR_AND_TRANSIT_DESCRIPTION} In depot_repair_and_transit_time_unit."
    )
    depot_repair_and_transit_time_unit: TimeUnit = Field(
        default="day", description="Time unit of depot_repair_and_transit_time."
    )
    max_stock_level: int | None = Field(
        default=None,
        ge=0,
        description="Highest total stock (depot and site) to tabulate; if omitted, from the item's pipelines.",
    )
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)

    @model_validator(mode="after")
    def _check_input_paths(self) -> ItemRawInput:
        check_input_paths(self)
        return self

    @model_validator(mode="after")
    def _times_in_whole_days(self) -> ItemRawInput:
        for name in _TIMES:
            value, unit = getattr(self, name), getattr(self, f"{name}_unit")
            if not math.isfinite(convert_duration(value, from_unit=unit, to_unit="day")):
                raise PydanticCustomError(
                    "too_many_days",
                    "{name} is too large to convert to days: {value} {unit}",
                    {"name": name, "value": value, "unit": unit},
                )
            if whole_days(value, unit) is None:
                raise PydanticCustomError(
                    "not_whole_days",
                    "{name} must be a whole number of days, as the model counts in days: round it to whole days",
                    {"name": name},
                )
        return self

    def days(self, name: str) -> int:
        """One of the three resupply times in whole days."""
        return whole_days(getattr(self, name), getattr(self, f"{name}_unit"))

    def path_checks(self) -> list[Check]:
        """Which path gave the removals per operating hour, and a warning for the other if
        it is complete and more than 1% away."""
        used, *others = complete_paths(self, "removals_per_operating_hour")
        rate = removals_from_path(self, used)
        checks = [
            Check(
                "precompute",
                self.item_name,
                f"The removals per operating hour can be computed from: {', '.join([used, *others])}.",
                f"They are taken from the {used} path: {rate:g} per operating hour.",
                "info",
            )
        ]
        for other in others:
            other_rate = removals_from_path(self, other)
            if not math.isfinite(other_rate) or abs(other_rate - rate) > PATHS_AGREE_WITHIN * rate:
                checks.append(
                    Check(
                        "precompute",
                        self.item_name,
                        f"The {other} path gives {other_rate:g} removals per operating hour, more than "
                        f"{PATHS_AGREE_WITHIN:.0%} away from the {used} path's {rate:g}.",
                        f"The {used} path's value is used; check which of the two inputs is right.",
                        "warning",
                    )
                )
        return checks


def removals_from_path(raw: ItemRawInput, path: str) -> float:
    """Removals of one installed unit per operating hour, from one complete path."""
    if path == "mtbr":
        return 1 / raw.mtbr_hours
    return raw.removals_per_1000_hours / 1000


class OperatingPeriodRawInput(BaseModel):
    """One period of the operating program, as a row of the `operating_program` sheet."""

    model_config = ConfigDict(allow_inf_nan=False)

    from_day: int = Field(
        ge=0, description="First day of the period; the period from day 0 also covers every day before it."
    )
    operating_hours_per_day: float = Field(
        ge=0, description="The whole fleet's operating hours on each day from from_day until the next period."
    )


class DepotSingleSiteMultiLRUOperatingProgramRawInput(BaseModel):
    """Raw organization input for Model 9."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[ItemRawInput] = Field(min_length=1)
    operating_program: list[OperatingPeriodRawInput] = Field(min_length=1)
    evaluation_day: int = Field(
        ge=0, description="The day at whose end backorders and availability are computed (day 0: routine operation)."
    )
    number_of_systems: int = Field(gt=0, description="Fleet size: the systems operating the program.")
    cost_cap: float | None = Field(
        default=None,
        gt=0,
        description="The shopping list stops at the first spare taking its cost to this; if omitted, every "
        "item's max_stock_level is bought.",
    )
    approximation: Approximation = Field(
        default="vari-metric",
        description="vari-metric (negative binomial site pipeline when the depot holds stock) or metric (Poisson).",
    )

    @field_validator("approximation", mode="before")
    @classmethod
    def _approximation_in_any_case(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("items")
    @classmethod
    def _item_names_differ(cls, items: list[ItemRawInput]) -> list[ItemRawInput]:
        refuse_repeated([item.item_name for item in items], "item_name", "items")
        return items

    @field_validator("operating_program")
    @classmethod
    def _program_from_day_0(cls, periods: list[OperatingPeriodRawInput]) -> list[OperatingPeriodRawInput]:
        counts = Counter(period.from_day for period in periods)
        repeated = sorted(day for day, count in counts.items() if count > 1)
        if repeated:
            raise PydanticCustomError(
                "repeated_from_day",
                "from_day must differ between periods; repeated: {days}",
                {"days": ", ".join(map(str, repeated))},
            )
        if 0 not in counts:
            raise PydanticCustomError(
                "no_day_0", "one period must start on day 0, the routine operation before the program changes", {}
            )
        return periods

    @model_validator(mode="after")
    def _stock_columns_differ(self) -> DepotSingleSiteMultiLRUOperatingProgramRawInput:
        position = {item.item_name: i for i, item in enumerate(self.items)}
        errors: list[InitErrorDetails] = [
            {
                "type": PydanticCustomError("shared_stock_column", shared_column_message(name, other)),
                "loc": ("items", position[name], "item_name"),
                "input": name,
            }
            for name, other in shared_stock_columns(position).items()
        ]
        if errors:
            # pydantic keeps these locations, each a row of the items sheet
            raise ValidationError.from_exception_data(type(self).__name__, errors)
        return self


def resolve(raw: DepotSingleSiteMultiLRUOperatingProgramRawInput) -> DepotSingleSiteMultiLRUOperatingProgramInput:
    """The model-ready input: removals per operating hour from the first
    complete path, times in whole days, the periods in order of day. An
    item without `max_stock_level` gets Model 1's default horizon for its
    largest pipeline on the evaluation day, and without `cost_cap` the list
    runs until every item reaches its `max_stock_level`."""
    program = sorted(raw.operating_program, key=lambda period: period.from_day)
    periods = [OperatingPeriod(**period.model_dump()) for period in program]
    hours = ProgramHours(periods)
    items = []
    for raw_item in raw.items:
        item = LRUItem(
            item_name=raw_item.item_name,
            unit_price=raw_item.unit_price,
            removals_per_operating_hour=removals_from_path(
                raw_item, complete_path(raw_item, "removals_per_operating_hour")
            ),
            quantity_per_system=raw_item.quantity_per_system,
            depot_repair_share=raw_item.depot_repair_share,
            site_repair_turnaround_time=raw_item.days("site_repair_turnaround_time"),
            order_and_shipping_time=raw_item.days("order_and_shipping_time"),
            depot_repair_and_transit_time=raw_item.days("depot_repair_and_transit_time"),
            max_stock_level=0,
            start_at_pipeline_mean=raw_item.start_at_pipeline_mean,
        )
        max_stock_level = raw_item.max_stock_level
        if max_stock_level is None:
            mean = largest_pipeline_mean(item, hours, raw.evaluation_day)
            if not math.isfinite(mean):
                raise ValueError(f"{item.item_name}: the mean number of units in its pipeline is not a finite number")
            max_stock_level = default_max_stock_level(mean)
        items.append(item.model_copy(update={"max_stock_level": max_stock_level}))

    cost_cap = raw.cost_cap
    if cost_cap is None:
        cost_cap = default_cost_cap([(item.item_name, item.max_stock_level, item.unit_price) for item in items]) or min(
            item.unit_price for item in items
        )
    return DepotSingleSiteMultiLRUOperatingProgramInput(
        items=items,
        operating_program=periods,
        evaluation_day=raw.evaluation_day,
        number_of_systems=raw.number_of_systems,
        cost_cap=cost_cap,
        approximation=raw.approximation,
    )
