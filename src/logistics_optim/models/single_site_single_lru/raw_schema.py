"""Organization-facing input for Model 1, and its resolution into the
model-ready `SingleSiteSingleLRUInput`.

Different organizations know different metrics. This schema accepts a
directly known demand rate, or one of three sets of fleet/reliability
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
    check_input_paths,
    complete_path,
    complete_paths,
    demand_rate_path_checks,
)
from logistics_optim.pipeline_start import START_DESCRIPTION
from logistics_optim.units import TimeUnit, days, per_day

from .compute import default_max_stock_level
from .schema import (
    REMOVALS_COUNTED,
    TURNAROUND_DESCRIPTION,
    SingleSiteSingleLRUInput,
)

# for every mean time between removals
NOT_MTBF = "A mean time between failures (MTBF) is another figure: do not enter it here."
# the rate columns' descriptions, the same in every model that has them: the item's removals as the
# workshop receives them, whatever quantity_per_system (Models 8 and 9 read theirs per installed unit)
MTBR_HOURS_DESCRIPTION = (
    "Mean time between removals (MTBR) of the item on one system, in operating hours, all its installed units "
    "together, as the workshop receives them (not calendar time: see mtbr_calendar_time); quantity_per_system does "
    f"not change it. {REMOVALS_COUNTED} {NOT_MTBF}"
)
MTBR_CALENDAR_TIME_DESCRIPTION = (
    "Mean time between removals (MTBR) of the item on one operating system, in calendar time, all its installed "
    "units together, in mtbr_calendar_time_unit; quantity_per_system does not change it. "
    f"{REMOVALS_COUNTED} {NOT_MTBF}"
)
REMOVALS_PER_1000_HOURS_DESCRIPTION = (
    "Removals of the item per 1,000 operating hours of a system, all its installed units together: "
    f"1000 / mtbr_hours; quantity_per_system does not change it. {REMOVALS_COUNTED}"
)


class SingleSiteSingleLRURawInput(BaseModel):
    """Raw organization input for Model 1.

    Provide at least one of (the first complete one is used, and the
    others are compared with it in `path_checks()`):

    - `demand_rate` directly;
    - `operating_hours_per_system` + `mtbr_hours` + `number_of_systems`, MTBR in
      operating hours: `number_of_systems * operating_hours_per_system / mtbr_hours`;
    - `mtbr_calendar_time` + `number_of_systems`, MTBR in calendar time per
      system: `number_of_systems / mtbr_calendar_time`;
    - `operating_hours_per_system` + `removals_per_1000_hours` +
      `number_of_systems`: `number_of_systems * operating_hours_per_system *
      removals_per_1000_hours / 1000`.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    # final field -> the alternative sets of raw fields that can supply it;
    # at least one set must be complete (`check_input_paths`); the first is used
    INPUT_PATHS: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = {
        "demand_rate": {
            "direct": ("demand_rate",),
            "derived": ("operating_hours_per_system", "mtbr_hours", "number_of_systems"),
            "calendar": ("mtbr_calendar_time", "number_of_systems"),
            "removal_rate": ("operating_hours_per_system", "removals_per_1000_hours", "number_of_systems"),
        }
    }

    # --- direct demand-rate path ---
    demand_rate: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Removals of the item per demand_rate_time_unit, all installed units together, if already known. "
            f"{REMOVALS_COUNTED}"
        ),
    )
    demand_rate_time_unit: TimeUnit = Field(default="day", description="Time unit of demand_rate.")

    # --- derived demand-rate path ---
    operating_hours_per_system: float | None = Field(
        default=None,
        gt=0,
        description="Operating hours per system per operating_hours_time_unit.",
    )
    operating_hours_time_unit: TimeUnit = Field(
        default="day", description="Time unit of operating_hours_per_system."
    )
    mtbr_hours: float | None = Field(
        default=None,
        gt=0,
        description=MTBR_HOURS_DESCRIPTION,
    )

    # --- calendar-time path ---
    mtbr_calendar_time: float | None = Field(
        default=None,
        gt=0,
        description=MTBR_CALENDAR_TIME_DESCRIPTION,
    )
    mtbr_calendar_time_unit: TimeUnit = Field(default="day", description="Time unit of mtbr_calendar_time.")

    # --- removal-rate path ---
    removals_per_1000_hours: float | None = Field(
        default=None, gt=0, description=REMOVALS_PER_1000_HOURS_DESCRIPTION
    )
    quantity_per_system: int = Field(default=1, ge=1, description="Units installed on each system.")

    # --- fleet size (required for every path but the direct one; optional otherwise,
    #     used for availability-target lookups downstream) ---
    number_of_systems: int | None = Field(
        default=None, gt=0, description="Fleet size the item is installed across."
    )

    # --- repair time ---
    repair_turnaround_time: float = Field(
        gt=0, description=f"{TURNAROUND_DESCRIPTION} In repair_turnaround_time_unit."
    )
    repair_turnaround_time_unit: TimeUnit = Field(default="day", description="Time unit of repair_turnaround_time.")

    # --- cost ---
    unit_price: float = Field(gt=0, description="Price of one spare.")

    # --- misc ---
    item_name: str = Field(default="item", description="Label used in output tables and plots.")
    max_stock_level: int | None = Field(
        default=None,
        ge=0,
        description="Tabulation horizon; auto-computed from the resolved demand rate and repair turnaround time if omitted.",
    )
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)

    @model_validator(mode="after")
    def _check_input_paths(self) -> SingleSiteSingleLRURawInput:
        check_input_paths(self)
        return self

    def path_checks(self) -> list[Check]:
        """Which path gave the demand rate, and a warning for each other
        complete path whose demand rate is more than 1% away from it."""
        paths = complete_paths(self, "demand_rate")
        return demand_rate_path_checks(self.item_name, paths, lambda path: demand_rate_from_path(self, path))


# the columns that give a demand rate, in any raw input that has them with this meaning
DEMAND_RATE_FIELDS = (
    "demand_rate",
    "demand_rate_time_unit",
    "operating_hours_per_system",
    "operating_hours_time_unit",
    "mtbr_hours",
    "mtbr_calendar_time",
    "mtbr_calendar_time_unit",
    "removals_per_1000_hours",
    "number_of_systems",
)


def demand_rate_columns(row: BaseModel, name: str) -> SingleSiteSingleLRURawInput:
    """Another model's `row` with `DEMAND_RATE_FIELDS` as this raw input,
    called `name`, for `demand_rate_from_path` and `path_checks()`; its
    repair time and price are placeholders, not used."""
    return SingleSiteSingleLRURawInput(
        **row.model_dump(include=set(DEMAND_RATE_FIELDS)), repair_turnaround_time=1.0, unit_price=1.0, item_name=name
    )


def demand_rate_from_path(raw: SingleSiteSingleLRURawInput, path: str) -> float:
    """The demand rate per day, from one complete path."""
    if path == "direct":
        return per_day(raw.demand_rate, raw.demand_rate_time_unit)
    if path == "calendar":
        mtbr = days(raw.mtbr_calendar_time, raw.mtbr_calendar_time_unit)
        if mtbr == 0:
            raise ValueError(f"{raw.item_name}: mtbr_calendar_time is zero once converted to days")
        return raw.number_of_systems / mtbr
    fleet_hours = raw.number_of_systems * per_day(raw.operating_hours_per_system, raw.operating_hours_time_unit)
    if path == "derived":
        return fleet_hours / raw.mtbr_hours
    return fleet_hours * raw.removals_per_1000_hours / 1000


def resolve(raw: SingleSiteSingleLRURawInput) -> SingleSiteSingleLRUInput:
    """Derive the model-ready input, normalizing all rates/durations to a
    common time unit before computing."""
    demand_rate = demand_rate_from_path(raw, complete_path(raw, "demand_rate"))

    repair_turnaround_time = days(raw.repair_turnaround_time, raw.repair_turnaround_time_unit)

    lam_t = demand_rate * repair_turnaround_time
    if not math.isfinite(lam_t):
        raise ValueError(
            f"{raw.item_name}: demand_rate * repair_turnaround_time is not a finite number "
            "once converted to a common time unit"
        )
    max_stock_level = raw.max_stock_level
    if max_stock_level is None:
        # generous horizon: well past where the Poisson tail is negligible
        max_stock_level = default_max_stock_level(lam_t)

    return SingleSiteSingleLRUInput(
        demand_rate=demand_rate,
        repair_turnaround_time=repair_turnaround_time,
        unit_price=raw.unit_price,
        max_stock_level=max_stock_level,
        item_name=raw.item_name,
        number_of_systems=raw.number_of_systems,
        start_at_pipeline_mean=raw.start_at_pipeline_mean,
    )
