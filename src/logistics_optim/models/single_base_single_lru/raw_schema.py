"""Organization-facing input for Model 1, and its resolution into the
model-ready `SingleBaseSingleLRUInput`.

Different organizations know different metrics. This schema accepts either a
directly known arrival rate, or the fleet/reliability metrics needed to
derive one, each tagged with its own time unit so `resolve()` can normalize
everything (via `logistics_optim.units`) before computing.
"""

from __future__ import annotations

import math
from typing import ClassVar

from pydantic import BaseModel, Field, model_validator
from pydantic_core import PydanticCustomError

from logistics_optim.units import TimeUnit, convert_duration, convert_rate

from .schema import SingleBaseSingleLRUInput

_RESOLUTION_TIME_UNIT: TimeUnit = "day"


class SingleBaseSingleLRURawInput(BaseModel):
    """Raw organization input for Model 1.

    Provide *either* `arrival_rate` directly, *or* `utilization_per_system`
    and `mtbr_hours` (plus `number_of_systems`) so the arrival rate can be
    derived as:

        arrival_rate = number_of_systems * utilization_per_system / mtbr_hours

    (fleet operating hours per unit time, divided by mean flight hours
    between removals).
    """

    # final field -> the alternative sets of raw fields that can supply it;
    # `_check_arrival_rate_path` enforces that exactly one set is given
    INPUT_PATHS: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = {
        "arrival_rate": {
            "direct": ("arrival_rate",),
            "derived": ("utilization_per_system", "mtbr_hours", "number_of_systems"),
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
        default=None, gt=0, description="Mean time between removals, in operating hours."
    )

    # --- fleet size (required for the derived path; optional otherwise,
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
    def _check_arrival_rate_path(self) -> SingleBaseSingleLRURawInput:
        has_direct = self.arrival_rate is not None
        has_derived_inputs = self.utilization_per_system is not None and self.mtbr_hours is not None

        if has_direct and has_derived_inputs:
            raise PydanticCustomError(
                "conflicting_input_paths",
                "provide either arrival_rate directly, or utilization_per_system + "
                "mtbr_hours to derive it — not both",
            )
        if not has_direct and not has_derived_inputs:
            raise PydanticCustomError(
                "missing_input_path",
                "provide either arrival_rate directly, or both utilization_per_system "
                "and mtbr_hours to derive it",
            )
        if has_derived_inputs and self.number_of_systems is None:
            raise PydanticCustomError(
                "missing_input_path", "number_of_systems is required to derive arrival_rate"
            )
        return self


def resolve(raw: SingleBaseSingleLRURawInput) -> SingleBaseSingleLRUInput:
    """Derive the model-ready input, normalizing all rates/durations to a
    common time unit before computing."""
    if raw.arrival_rate is not None:
        arrival_rate = convert_rate(
            raw.arrival_rate, from_unit=raw.arrival_rate_time_unit, to_unit=_RESOLUTION_TIME_UNIT
        )
    else:
        utilization_per_resolution_unit = convert_rate(
            raw.utilization_per_system,
            from_unit=raw.utilization_time_unit,
            to_unit=_RESOLUTION_TIME_UNIT,
        )
        # fleet operating hours per resolution unit, divided by hours/removal
        arrival_rate = raw.number_of_systems * utilization_per_resolution_unit / raw.mtbr_hours

    mean_repair_time = convert_duration(
        raw.mean_repair_time, from_unit=raw.mean_repair_time_unit, to_unit=_RESOLUTION_TIME_UNIT
    )

    max_stock_level = raw.max_stock_level
    if max_stock_level is None:
        lam_t = arrival_rate * mean_repair_time
        # generous horizon: well past where the Poisson tail is negligible
        max_stock_level = math.ceil(lam_t + 10 * math.sqrt(lam_t) + 10)

    return SingleBaseSingleLRUInput(
        arrival_rate=arrival_rate,
        mean_repair_time=mean_repair_time,
        unit_cost=raw.unit_cost,
        max_stock_level=max_stock_level,
        item_name=raw.item_name,
        number_of_systems=raw.number_of_systems,
    )
