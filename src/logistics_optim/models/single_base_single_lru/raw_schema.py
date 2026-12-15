"""Organization-facing input for Model 1, and its resolution into the
model-ready `SingleBaseSingleLRUInput`.

Different organizations know different metrics. This schema accepts a
directly known arrival rate, or one of three sets of fleet/reliability
metrics to derive it from, each tagged with its own time unit so
`resolve()` can normalize everything (via `logistics_optim.units`) before
computing.
"""

from __future__ import annotations

import math
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from logistics_optim.checks import Check
from logistics_optim.input_paths import (
    arrival_rate_path_checks,
    check_input_paths,
    complete_path,
    complete_paths,
)
from logistics_optim.units import TimeUnit, days, per_day

from .compute import default_max_stock_level
from .schema import SingleBaseSingleLRUInput


class SingleBaseSingleLRURawInput(BaseModel):
    """Raw organization input for Model 1.

    Provide at least one of (the first complete one is used, and the
    others are compared with it in `path_checks()`):

    - `arrival_rate` directly;
    - `utilization_per_system` + `mtbr_hours` + `number_of_systems`, MTBR in
      operating hours: `number_of_systems * utilization_per_system / mtbr_hours`;
    - `mtbr_calendar_time` + `number_of_systems`, MTBR in calendar time per
      system: `number_of_systems / mtbr_calendar_time`;
    - `utilization_per_system` + `removals_per_1000_hours` +
      `number_of_systems`: `number_of_systems * utilization_per_system *
      removals_per_1000_hours / 1000`.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    # final field -> the alternative sets of raw fields that can supply it;
    # at least one set must be complete (`check_input_paths`); the first is used
    INPUT_PATHS: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = {
        "arrival_rate": {
            "direct": ("arrival_rate",),
            "derived": ("utilization_per_system", "mtbr_hours", "number_of_systems"),
            "calendar": ("mtbr_calendar_time", "number_of_systems"),
            "removal_rate": ("utilization_per_system", "removals_per_1000_hours", "number_of_systems"),
        }
    }

    # --- direct arrival-rate path ---
    arrival_rate: float | None = Field(
        default=None, gt=0, description="Defect arrivals per arrival_rate_time_unit, if already known."
    )
    arrival_rate_time_unit: TimeUnit = Field(default="day", description="Time unit of arrival_rate.")

    # --- derived arrival-rate path ---
    utilization_per_system: float | None = Field(
        default=None,
        gt=0,
        description="Operating/flight hours per system per utilization_time_unit.",
    )
    utilization_time_unit: TimeUnit = Field(
        default="day", description="Time unit of utilization_per_system."
    )
    mtbr_hours: float | None = Field(
        default=None,
        gt=0,
        description="Mean time between removals, in operating hours (not calendar time: see mtbr_calendar_time).",
    )

    # --- calendar-time path ---
    mtbr_calendar_time: float | None = Field(
        default=None,
        gt=0,
        description="Mean calendar time between removals on one system, in mtbr_calendar_time_unit.",
    )
    mtbr_calendar_time_unit: TimeUnit = Field(default="day", description="Time unit of mtbr_calendar_time.")

    # --- removal-rate path ---
    removals_per_1000_hours: float | None = Field(
        default=None, gt=0, description="Removals per 1,000 operating hours: 1000 / mtbr_hours."
    )

    # --- fleet size (required for every path but the direct one; optional otherwise,
    #     used for availability-target lookups downstream) ---
    number_of_systems: int | None = Field(
        default=None, gt=0, description="Fleet size the item is installed across."
    )

    # --- repair time ---
    mean_repair_time: float = Field(
        gt=0, description="Expected repair time per unit, in mean_repair_time_unit."
    )
    mean_repair_time_unit: TimeUnit = Field(default="day", description="Time unit of mean_repair_time.")

    # --- cost ---
    unit_cost: float = Field(gt=0, description="Cost per spare unit.")

    # --- misc ---
    item_name: str = Field(default="item", description="Label used in output tables and plots.")
    max_stock_level: int | None = Field(
        default=None,
        ge=0,
        description="Tabulation horizon; auto-computed from the resolved arrival rate/repair time if omitted.",
    )

    @model_validator(mode="after")
    def _check_input_paths(self) -> SingleBaseSingleLRURawInput:
        check_input_paths(self)
        return self

    def path_checks(self) -> list[Check]:
        """Which path gave the arrival rate, and a warning for each other
        complete path whose arrival rate is more than 1% away from it."""
        paths = complete_paths(self, "arrival_rate")
        return arrival_rate_path_checks(self.item_name, paths, lambda path: arrival_rate_from_path(self, path))


# the columns that give an arrival rate, in any raw input that has them with this meaning
ARRIVAL_RATE_FIELDS = (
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


def arrival_rate_columns(row: BaseModel, name: str) -> SingleBaseSingleLRURawInput:
    """Another model's `row` with `ARRIVAL_RATE_FIELDS` as this raw input,
    called `name`, for `arrival_rate_from_path` and `path_checks()`; its
    repair time and cost are placeholders, not used."""
    return SingleBaseSingleLRURawInput(
        **row.model_dump(include=set(ARRIVAL_RATE_FIELDS)), mean_repair_time=1.0, unit_cost=1.0, item_name=name
    )


def arrival_rate_from_path(raw: SingleBaseSingleLRURawInput, path: str) -> float:
    """The arrival rate per day, from one complete path."""
    if path == "direct":
        return per_day(raw.arrival_rate, raw.arrival_rate_time_unit)
    if path == "calendar":
        mtbr = days(raw.mtbr_calendar_time, raw.mtbr_calendar_time_unit)
        if mtbr == 0:
            raise ValueError(f"{raw.item_name}: mtbr_calendar_time is zero once converted to days")
        return raw.number_of_systems / mtbr
    fleet_hours = raw.number_of_systems * per_day(raw.utilization_per_system, raw.utilization_time_unit)
    if path == "derived":
        return fleet_hours / raw.mtbr_hours
    return fleet_hours * raw.removals_per_1000_hours / 1000


def resolve(raw: SingleBaseSingleLRURawInput) -> SingleBaseSingleLRUInput:
    """Derive the model-ready input, normalizing all rates/durations to a
    common time unit before computing."""
    arrival_rate = arrival_rate_from_path(raw, complete_path(raw, "arrival_rate"))

    mean_repair_time = days(raw.mean_repair_time, raw.mean_repair_time_unit)

    lam_t = arrival_rate * mean_repair_time
    if not math.isfinite(lam_t):
        raise ValueError(
            f"{raw.item_name}: arrival_rate * mean_repair_time is not a finite number "
            "once converted to a common time unit"
        )
    max_stock_level = raw.max_stock_level
    if max_stock_level is None:
        # generous horizon: well past where the Poisson tail is negligible
        max_stock_level = default_max_stock_level(lam_t)

    return SingleBaseSingleLRUInput(
        arrival_rate=arrival_rate,
        mean_repair_time=mean_repair_time,
        unit_cost=raw.unit_cost,
        max_stock_level=max_stock_level,
        item_name=raw.item_name,
        number_of_systems=raw.number_of_systems,
    )
