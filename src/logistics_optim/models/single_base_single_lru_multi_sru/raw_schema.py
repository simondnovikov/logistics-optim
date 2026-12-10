"""Organization-facing input for Model 4, and its resolution into the
model-ready `SingleBaseSingleLRUMultiSRUInput`.

Three sheets: `items` (the one LRU: name, cost, repair time, and optionally
its arrival rate in any of Model 1's ways), `srus` (one row per SRU, its
arrival rate given directly or as its share of the LRU's) and `settings`
(cost cap, approximation, fleet size). Each time carries its own unit;
`resolve()` converts them all via `logistics_optim.units`.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, ClassVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from logistics_optim.checks import Check
from logistics_optim.input_paths import check_input_paths, complete_path, complete_paths
from logistics_optim.units import TimeUnit, convert_duration, convert_rate

from ..single_base_single_lru.compute import default_max_stock_level
from ..single_base_single_lru.raw_schema import (
    PATHS_AGREE_WITHIN,
    SingleBaseSingleLRURawInput,
    arrival_rate_from_path,
)
from .schema import Approximation, SingleBaseSingleLRUMultiSRUInput

_RESOLUTION_TIME_UNIT: TimeUnit = "day"

# the LRU's columns that Model 1's raw input has too, with the same meaning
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
    """The one LRU, as a row of the `items` sheet. Its arrival rate is
    optional, in any of Model 1's ways: it is needed only when an SRU gives
    its share of the LRU's failures instead of its own rate."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(default="item", description="Label used in output tables and plots.")
    unit_cost: float = Field(gt=0, description="Cost per spare LRU.")
    mean_repair_time: float = Field(
        ge=0,
        description=(
            "Time to repair a defect LRU when a spare of the SRU it needs is in stock, in mean_repair_time_unit; "
            "may be 0."
        ),
    )
    mean_repair_time_unit: TimeUnit = Field(default="day", description="Time unit of mean_repair_time.")
    arrival_rate: float | None = Field(
        default=None,
        gt=0,
        description="LRU defects per arrival_rate_time_unit; needed only for SRUs given by share_of_lru_failures.",
    )
    arrival_rate_time_unit: TimeUnit = Field(default="day", description="Time unit of arrival_rate.")
    utilization_per_system: float | None = Field(
        default=None, gt=0, description="Operating/flight hours per system per utilization_time_unit."
    )
    utilization_time_unit: TimeUnit = Field(default="day", description="Time unit of utilization_per_system.")
    mtbr_hours: float | None = Field(
        default=None,
        gt=0,
        description="Mean time between removals of the LRU, in operating hours (not calendar time).",
    )
    mtbr_calendar_time: float | None = Field(
        default=None,
        gt=0,
        description="Mean calendar time between removals of the LRU on one system, in mtbr_calendar_time_unit.",
    )
    mtbr_calendar_time_unit: TimeUnit = Field(default="day", description="Time unit of mtbr_calendar_time.")
    removals_per_1000_hours: float | None = Field(
        default=None, gt=0, description="Removals of the LRU per 1,000 operating hours: 1000 / mtbr_hours."
    )
    number_of_systems: int | None = Field(default=None, gt=0, description="Fleet size the LRU is installed across.")

    def gives_arrival_rate(self) -> bool:
        """Whether one of Model 1's ways of giving the arrival rate is complete."""
        paths = SingleBaseSingleLRURawInput.INPUT_PATHS["arrival_rate"].values()
        return any(all(getattr(self, field) is not None for field in path) for path in paths)

    def as_model_1(self) -> SingleBaseSingleLRURawInput:
        """The LRU's arrival-rate columns as Model 1's raw input (its repair
        time and cost are placeholders, not used); only when
        `gives_arrival_rate()`."""
        return SingleBaseSingleLRURawInput(
            **self.model_dump(include=set(_ARRIVAL_RATE_FIELDS)),
            mean_repair_time=1.0,
            unit_cost=1.0,
            item_name=self.item_name,
        )

    def arrival_rate_per_day(self) -> float | None:
        """The LRU's arrival rate per day from its first complete path, or
        None when it gives none."""
        if not self.gives_arrival_rate():
            return None
        model_1 = self.as_model_1()
        return arrival_rate_from_path(model_1, complete_path(model_1, "arrival_rate"))


class SRURawInput(BaseModel):
    """One SRU, as a row of the `srus` sheet."""

    model_config = ConfigDict(allow_inf_nan=False)

    INPUT_PATHS: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = {
        "arrival_rate": {"direct": ("arrival_rate",), "share": ("share_of_lru_failures",)}
    }

    sru_name: str = Field(description="Label for this SRU, used in output tables and plots.")
    unit_cost: float = Field(gt=0, description="Cost per spare unit of this SRU.")
    mean_repair_time: float = Field(
        gt=0, description="Expected repair time of a defect unit of this SRU, in mean_repair_time_unit."
    )
    mean_repair_time_unit: TimeUnit = Field(default="day", description="Time unit of mean_repair_time.")
    arrival_rate: float | None = Field(
        default=None, gt=0, description="Defects of this SRU per arrival_rate_time_unit, if known."
    )
    arrival_rate_time_unit: TimeUnit = Field(default="day", description="Time unit of arrival_rate.")
    share_of_lru_failures: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description="Fraction of the LRU's defects that are in this SRU; needs the LRU's arrival rate on items.",
    )

    def arrival_rate_per_day(self, path: str, lru_rate: float | None) -> float:
        """This SRU's arrival rate per day from one complete path, given the
        LRU's rate per day (None when the LRU gives none)."""
        if path == "direct":
            return convert_rate(self.arrival_rate, from_unit=self.arrival_rate_time_unit, to_unit=_RESOLUTION_TIME_UNIT)
        if lru_rate is None:
            raise ValueError("the items sheet gives no arrival rate for the LRU")
        return self.share_of_lru_failures * lru_rate

    def path_checks(self, lru_rate: float | None) -> list[Check]:
        """Which path gave the arrival rate, and a warning for the other
        complete path when it is more than 1% away or cannot be computed."""
        used, *others = complete_paths(self, "arrival_rate")
        rate = self.arrival_rate_per_day(used, lru_rate)
        checks = [
            Check(
                "precompute",
                self.sru_name,
                f"The arrival rate can be computed from: {', '.join([used, *others])}.",
                f"It is taken from the {used} path: {rate:g} per {_RESOLUTION_TIME_UNIT}.",
                "info",
            )
        ]
        for other in others:
            try:
                other_rate = self.arrival_rate_per_day(other, lru_rate)
            except ValueError as error:
                checks.append(
                    Check(
                        "precompute",
                        self.sru_name,
                        f"The {other} path's arrival rate cannot be computed: {error}.",
                        f"The {used} path's value is used; check the {other} path's inputs.",
                        "warning",
                    )
                )
                continue
            if abs(other_rate - rate) > PATHS_AGREE_WITHIN * rate:
                checks.append(
                    Check(
                        "precompute",
                        self.sru_name,
                        f"The {other} path gives an arrival rate of {other_rate:g} per {_RESOLUTION_TIME_UNIT}, "
                        f"more than {PATHS_AGREE_WITHIN:.0%} away from the {used} path's {rate:g}.",
                        f"The {used} path's value is used; check which of the two inputs is right.",
                        "warning",
                    )
                )
        return checks

    @model_validator(mode="after")
    def _check_input_paths(self) -> SRURawInput:
        check_input_paths(self)
        return self


class SingleBaseSingleLRUMultiSRURawInput(BaseModel):
    """Raw organization input for Model 4."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[ItemRawInput] = Field(min_length=1, max_length=1)
    srus: list[SRURawInput] = Field(min_length=1)
    cost_cap: float | None = Field(
        default=None,
        gt=0,
        description="C^max; if omitted, the cost of enough spare LRUs to cover its pipeline with no SRU stock.",
    )
    approximation: Approximation = Field(
        default="vari-metric",
        description="vari-metric (negative binomial LRU pipeline when any SRU is stocked) or metric (Poisson).",
    )
    number_of_systems: int | None = Field(
        default=None,
        gt=0,
        description="Fleet size, for availability targets; if omitted, the items sheet's.",
    )

    @field_validator("approximation", mode="before")
    @classmethod
    def _approximation_in_any_case(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("srus")
    @classmethod
    def _srus(cls, srus: list[SRURawInput], info: ValidationInfo) -> list[SRURawInput]:
        counts = Counter(sru.sru_name for sru in srus)
        repeated = sorted(name for name, count in counts.items() if count > 1)
        if repeated:
            raise PydanticCustomError(
                "repeated_sru_name",
                "sru_name must differ between SRUs; repeated: {names}",
                {"names": ", ".join(repeated)},
            )
        items = info.data.get("items")
        if items is None:
            return srus
        (item,) = items
        if item.item_name in counts:
            raise PydanticCustomError(
                "sru_named_as_lru", "no SRU may have the LRU's item_name, {name}", {"name": item.item_name}
            )
        by_share = [sru.sru_name for sru in srus if complete_path(sru, "arrival_rate") == "share"]
        if by_share and not item.gives_arrival_rate():
            raise PydanticCustomError(
                "missing_lru_arrival_rate",
                "{names} give share_of_lru_failures, which needs the LRU's arrival rate on the items sheet",
                {"names": ", ".join(by_share)},
            )
        return srus


def _days(value: float, unit: TimeUnit) -> float:
    return convert_duration(value, from_unit=unit, to_unit=_RESOLUTION_TIME_UNIT)


def sru_arrival_rates(raw: SingleBaseSingleLRUMultiSRURawInput) -> dict[str, float]:
    """Each SRU's arrival rate per day, from its first complete path."""
    lru_rate = raw.items[0].arrival_rate_per_day()
    return {
        sru.sru_name: sru.arrival_rate_per_day(complete_path(sru, "arrival_rate"), lru_rate) for sru in raw.srus
    }


def resolve(raw: SingleBaseSingleLRUMultiSRURawInput) -> SingleBaseSingleLRUMultiSRUInput:
    """Derive the model-ready input with every rate and time in days. If
    omitted, `cost_cap` is the cost of Model 1's default horizon of spare
    LRUs for the LRU's pipeline with no SRU stock, and `number_of_systems`
    the items sheet's."""
    (item,) = raw.items
    rates = sru_arrival_rates(raw)
    lru_time = _days(item.mean_repair_time, item.mean_repair_time_unit)
    sru_times = {sru.sru_name: _days(sru.mean_repair_time, sru.mean_repair_time_unit) for sru in raw.srus}

    pipeline = math.fsum(rates.values()) * lru_time + math.fsum(rates[name] * sru_times[name] for name in rates)
    if not math.isfinite(pipeline):
        raise ValueError(
            f"{item.item_name}: the SRUs' arrival rates times the repair times are not a finite number once "
            "converted to a common time unit"
        )
    cost_cap = raw.cost_cap
    if cost_cap is None:
        cost_cap = item.unit_cost * default_max_stock_level(pipeline)

    return SingleBaseSingleLRUMultiSRUInput(
        item_name=item.item_name,
        unit_cost=item.unit_cost,
        mean_repair_time=lru_time,
        srus=[
            {
                "sru_name": sru.sru_name,
                "arrival_rate": rates[sru.sru_name],
                "mean_repair_time": sru_times[sru.sru_name],
                "unit_cost": sru.unit_cost,
            }
            for sru in raw.srus
        ],
        cost_cap=cost_cap,
        approximation=raw.approximation,
        number_of_systems=raw.number_of_systems if raw.number_of_systems is not None else item.number_of_systems,
    )
