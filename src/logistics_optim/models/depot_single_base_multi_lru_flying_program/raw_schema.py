"""Organization-facing input for Model 9, and its resolution into the
model-ready `DepotSingleBaseMultiLRUFlyingProgramInput`.

Three sheets: `items` (one row per LRU: price, failure rate per operating hour
in either of two ways, quantity per system, NRTS share, the three resupply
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

from ..single_base_single_lru.compute import default_max_stock_level
from .compute import ProgramHours, largest_pipeline_mean
from .schema import (
    Approximation,
    DepotSingleBaseMultiLRUFlyingProgramInput,
    LRUItem,
    OperatingPeriod,
    shared_column_message,
    shared_stock_columns,
)

# a time within this many days of a whole number of days is that number
WHOLE_DAY_TOLERANCE = 1e-9

_TIMES = ("base_repair_time", "order_and_ship_time", "depot_repair_time")


def whole_days(value: float, unit: TimeUnit) -> int | None:
    """`value` in `unit` as a whole number of days, or None if it is not one
    (or too many days for a double)."""
    days = convert_duration(value, from_unit=unit, to_unit="day")
    if not math.isfinite(days):
        return None
    nearest = round(days)
    return int(nearest) if abs(days - nearest) <= WHOLE_DAY_TOLERANCE * max(1.0, days) else None


class ItemRawInput(BaseModel):
    """One LRU, as a row of the `items` sheet. Its failure rate per operating
    hour is given in either of two ways (`INPUT_PATHS`), with column names
    Models 1 to 7, 10 and 11 also use: here per installed unit, there per system, all
    units together, so at a `quantity_per_system` above 1 they differ."""

    model_config = ConfigDict(allow_inf_nan=False)

    INPUT_PATHS: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = {
        "failures_per_operating_hour": {
            "mtbr": ("mtbr_hours",),
            "removal_rate": ("removals_per_1000_hours",),
        }
    }

    item_name: str = Field(description="Label used in output tables and plots.")
    unit_price: float = Field(gt=0, description="Price of one spare, the same at the depot and the base.")
    mtbr_hours: float | None = Field(
        default=None,
        gt=0,
        description="Mean operating hours between removals of one installed unit (not of one system): a system's "
        "removals of the item are quantity_per_system times as many.",
    )
    removals_per_1000_hours: float | None = Field(
        default=None,
        gt=0,
        description="Removals of one installed unit (not of one system) per 1,000 operating hours: 1000 / mtbr_hours; "
        "a system's are quantity_per_system times as many.",
    )
    quantity_per_system: int = Field(default=1, ge=1, description="Units installed on each system.")
    nrts_share: float = Field(
        ge=0, le=1, description="Share of failures not reparable at the base, sent to the depot (NRTS), from 0 to 1."
    )
    base_repair_time: float = Field(ge=0, description="Repair time at the base, in base_repair_time_unit.")
    base_repair_time_unit: TimeUnit = Field(default="day", description="Time unit of base_repair_time.")
    order_and_ship_time: float = Field(
        ge=0, description="Time from the base's order to the depot's unit arriving, in order_and_ship_time_unit."
    )
    order_and_ship_time_unit: TimeUnit = Field(default="day", description="Time unit of order_and_ship_time.")
    depot_repair_time: float = Field(
        ge=0,
        description="Repair time at the depot, including the transport of the defect unit there, in its _unit.",
    )
    depot_repair_time_unit: TimeUnit = Field(default="day", description="Time unit of depot_repair_time.")
    max_stock_level: int | None = Field(
        default=None,
        ge=0,
        description="Highest total stock (depot and base) to tabulate; if omitted, from the item's pipelines.",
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
        """Which path gave the failure rate, and a warning for the other if
        it is complete and more than 1% away."""
        used, *others = complete_paths(self, "failures_per_operating_hour")
        rate = failures_from_path(self, used)
        checks = [
            Check(
                "precompute",
                self.item_name,
                f"The failures per operating hour can be computed from: {', '.join([used, *others])}.",
                f"They are taken from the {used} path: {rate:g} per operating hour.",
                "info",
            )
        ]
        for other in others:
            other_rate = failures_from_path(self, other)
            if not math.isfinite(other_rate) or abs(other_rate - rate) > PATHS_AGREE_WITHIN * rate:
                checks.append(
                    Check(
                        "precompute",
                        self.item_name,
                        f"The {other} path gives {other_rate:g} failures per operating hour, more than "
                        f"{PATHS_AGREE_WITHIN:.0%} away from the {used} path's {rate:g}.",
                        f"The {used} path's value is used; check which of the two inputs is right.",
                        "warning",
                    )
                )
        return checks


def failures_from_path(raw: ItemRawInput, path: str) -> float:
    """Failures of one installed unit per operating hour, from one complete path."""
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


class DepotSingleBaseMultiLRUFlyingProgramRawInput(BaseModel):
    """Raw organization input for Model 9."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[ItemRawInput] = Field(min_length=1)
    operating_program: list[OperatingPeriodRawInput] = Field(min_length=1)
    evaluation_day: int = Field(
        ge=0, description="The day at whose end backorders and availability are computed (day 0: peacetime)."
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
        description="vari-metric (negative binomial base pipeline when the depot holds stock) or metric (Poisson).",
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
                "no_day_0", "one period must start on day 0, the peacetime operation before the program changes", {}
            )
        return periods

    @model_validator(mode="after")
    def _stock_columns_differ(self) -> DepotSingleBaseMultiLRUFlyingProgramRawInput:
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


def resolve(raw: DepotSingleBaseMultiLRUFlyingProgramRawInput) -> DepotSingleBaseMultiLRUFlyingProgramInput:
    """The model-ready input: failures per operating hour from the first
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
            failures_per_operating_hour=failures_from_path(
                raw_item, complete_path(raw_item, "failures_per_operating_hour")
            ),
            quantity_per_system=raw_item.quantity_per_system,
            nrts_share=raw_item.nrts_share,
            base_repair_time=raw_item.days("base_repair_time"),
            order_and_ship_time=raw_item.days("order_and_ship_time"),
            depot_repair_time=raw_item.days("depot_repair_time"),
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
    return DepotSingleBaseMultiLRUFlyingProgramInput(
        items=items,
        operating_program=periods,
        evaluation_day=raw.evaluation_day,
        number_of_systems=raw.number_of_systems,
        cost_cap=cost_cap,
        approximation=raw.approximation,
    )
