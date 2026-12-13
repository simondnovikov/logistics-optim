"""Organization-facing input for Model 7, and its resolution into the
model-ready `FiniteFleetRepairChannelsInput`.

One sheet, `items`, with a single row: the LRU, the fleet, the failure rate
in any of Model 1's ways (`INPUT_PATHS`, the same), the routing to the two
workshops, their repair times, the three prices and, optionally, the bounds
on a design. Each time carries its own unit; `resolve()` converts them all
via `logistics_optim.units`.
"""

from __future__ import annotations

import math
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from logistics_optim.checks import Check
from logistics_optim.input_paths import check_input_paths, complete_path
from logistics_optim.units import TimeUnit, convert_duration

from ..single_base_single_lru.compute import default_max_stock_level
from ..single_base_single_lru.raw_schema import (
    SingleBaseSingleLRURawInput,
    arrival_rate_from_path,
)
from .schema import FiniteFleetRepairChannelsInput

_RESOLUTION_TIME_UNIT: TimeUnit = "day"

# the columns that Model 1's raw input has too, with the same meaning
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


class FiniteFleetRepairChannelsRawInput(BaseModel):
    """Raw organization input for Model 7. The fleet's failure rate is given
    in any of the ways Model 1's raw input accepts (the first complete one
    is used); it is the rate while every system operates, and each
    operating system fails at that rate divided by `number_of_systems`."""

    model_config = ConfigDict(allow_inf_nan=False)

    INPUT_PATHS: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = SingleBaseSingleLRURawInput.INPUT_PATHS

    item_name: str = Field(default="item", description="Label used in output tables and plots.")
    number_of_systems: int = Field(
        gt=0, description="Systems that should be operating, each with one of this LRU installed."
    )
    arrival_rate: float | None = Field(
        default=None,
        gt=0,
        description="Failures per arrival_rate_time_unit across the fleet while every system operates, if already known.",
    )
    arrival_rate_time_unit: TimeUnit = Field(default="day", description="Time unit of arrival_rate.")
    utilization_per_system: float | None = Field(
        default=None, gt=0, description="Operating/flight hours per operating system per utilization_time_unit."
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
        description="Mean calendar time between removals on one operating system, in mtbr_calendar_time_unit.",
    )
    mtbr_calendar_time_unit: TimeUnit = Field(default="day", description="Time unit of mtbr_calendar_time.")
    removals_per_1000_hours: float | None = Field(
        default=None, gt=0, description="Removals per 1,000 operating hours: 1000 / mtbr_hours."
    )
    share_to_base_repair: float = Field(
        ge=0,
        le=1,
        description="Share of failed LRUs sent to the base workshop; the rest go straight to the depot.",
    )
    share_base_repair_to_depot: float = Field(
        ge=0, le=1, description="Share of the LRUs sent to the base workshop that it cannot fix and sends on to the depot."
    )
    base_mean_repair_time: float = Field(
        gt=0, description="Expected repair time of one LRU in one base repair channel, in base_mean_repair_time_unit."
    )
    base_mean_repair_time_unit: TimeUnit = Field(default="day", description="Time unit of base_mean_repair_time.")
    depot_mean_repair_time: float = Field(
        gt=0, description="Expected repair time of one LRU in one depot repair channel, in depot_mean_repair_time_unit."
    )
    depot_mean_repair_time_unit: TimeUnit = Field(default="day", description="Time unit of depot_mean_repair_time.")
    unit_cost: float = Field(gt=0, description="Cost per spare LRU.")
    base_channel_cost: float = Field(gt=0, description="Cost per repair channel at the base, in unit_cost's currency.")
    depot_channel_cost: float = Field(gt=0, description="Cost per repair channel at the depot, in unit_cost's currency.")
    max_stock_level: int | None = Field(
        default=None, ge=0, description="Most spares a design may hold; if omitted, set from the repair pipeline."
    )
    max_base_channels: int | None = Field(
        default=None, gt=0, description="Most base repair channels a design may have; if omitted, set from the base's load."
    )
    max_depot_channels: int | None = Field(
        default=None,
        gt=0,
        description="Most depot repair channels a design may have; if omitted, set from the depot's load.",
    )

    @model_validator(mode="after")
    def _check_input_paths(self) -> FiniteFleetRepairChannelsRawInput:
        check_input_paths(self)
        return self

    def as_model_1(self) -> SingleBaseSingleLRURawInput:
        """The failure-rate columns as Model 1's raw input (its repair time
        and cost are placeholders, not used)."""
        return SingleBaseSingleLRURawInput(
            **self.model_dump(include=set(_ARRIVAL_RATE_FIELDS)),
            mean_repair_time=1.0,
            unit_cost=1.0,
            item_name=self.item_name,
        )

    def precompute_checks(self) -> list[Check]:
        """Model 1's record of which path gave the failure rate, then one
        `info` check per bound of the design that was left out and set by
        `resolve()`."""
        checks = self.as_model_1().path_checks()
        loads = repair_loads(self)
        bounds = default_bounds(self)
        explained = {
            "max_stock_level": f"Model 1's horizon on the repair pipeline with every system operating and a free "
            f"channel for every LRU ({loads['base'] + loads['depot']:.6g})",
            "max_base_channels": f"Model 1's horizon on the base's load, the LRUs in base repair under the same "
            f"assumptions ({loads['base']:.6g}), at most number_of_systems + max_stock_level",
            "max_depot_channels": f"Model 1's horizon on the depot's load ({loads['depot']:.6g}), at most "
            "number_of_systems + max_stock_level",
        }
        for name, workshop in (("max_base_channels", "base"), ("max_depot_channels", "depot")):
            if not reaches(self)[workshop]:
                explained[name] = f"no failed LRU reaches the {workshop}, so its channels change nothing"
            elif math.isinf(loads[workshop]):
                explained[name] = (
                    f"the {workshop}'s load, the LRUs in {workshop} repair with every system operating and a free "
                    "channel for every LRU, is not finite in doubles, so the bound is number_of_systems + "
                    "max_stock_level, the most LRUs that can be in repair"
                )
        for name, reason in explained.items():
            if getattr(self, name) is None:
                checks.append(
                    Check(
                        "precompute",
                        self.item_name,
                        f"{name} was not given.",
                        f"It is set to {bounds[name]}: {reason}.",
                        "info",
                    )
                )
        return checks


def _in_days(raw: FiniteFleetRepairChannelsRawInput, name: str, value: float) -> float:
    # an input finite and positive in its own unit can over- or underflow in days
    if not 0 < value < math.inf:
        raise ValueError(f"{raw.item_name}: {name} is not a positive finite number once converted to days ({value:g})")
    return value


def _days(raw: FiniteFleetRepairChannelsRawInput, name: str) -> float:
    days = convert_duration(getattr(raw, name), from_unit=getattr(raw, f"{name}_unit"), to_unit=_RESOLUTION_TIME_UNIT)
    return _in_days(raw, name, days)


def failure_rate(raw: FiniteFleetRepairChannelsRawInput) -> float:
    """One operating system's failure rate per day: the fleet's rate from
    the first complete path over `number_of_systems`. `ValueError` if it is
    not a positive finite number."""
    model_1 = raw.as_model_1()
    path = complete_path(model_1, "arrival_rate")
    rate = arrival_rate_from_path(model_1, path) / raw.number_of_systems
    if not 0 < rate < math.inf:
        columns = ", ".join(raw.INPUT_PATHS["arrival_rate"][path])
        raise ValueError(
            f"{raw.item_name}: the failure rate of one system per day, from {columns} (the {path} path), is not a "
            f"positive finite number ({rate:g})"
        )
    return rate


def reaches(raw: FiniteFleetRepairChannelsRawInput) -> dict[str, bool]:
    """Whether any failed LRU is routed to each workshop."""
    alpha, beta = raw.share_to_base_repair, raw.share_base_repair_to_depot
    return {"base": alpha > 0, "depot": 1 - alpha + alpha * beta > 0}


def repair_loads(raw: FiniteFleetRepairChannelsRawInput) -> dict[str, float]:
    """The mean number of LRUs in repair at each workshop with every system
    operating and a channel free for every LRU: the fleet's failure rate
    times the share routed there times the repair time."""
    alpha, beta = raw.share_to_base_repair, raw.share_base_repair_to_depot
    fleet_rate = failure_rate(raw) * raw.number_of_systems
    return {
        "base": fleet_rate * alpha * _days(raw, "base_mean_repair_time"),
        "depot": fleet_rate * (1 - alpha + alpha * beta) * _days(raw, "depot_mean_repair_time"),
    }


def default_bounds(raw: FiniteFleetRepairChannelsRawInput) -> dict[str, int]:
    """The bounds of a design: those given, and for those left out Model 1's
    horizon (`default_max_stock_level`) on the repair pipeline, for the
    spares, and on each workshop's load, for its channels, at most the most
    LRUs that can be in repair (all of them, for a load infinite in
    doubles); 1 channel for a workshop no LRU is routed to. `ValueError` if
    `max_stock_level` is left out and the pipeline is not finite."""
    loads = repair_loads(raw)
    if raw.max_stock_level is None and not math.isfinite(loads["base"] + loads["depot"]):
        raise ValueError(
            f"{raw.item_name}: the failure rate times the repair times is not a finite number once converted to a "
            "common time unit, so max_stock_level cannot be set from it; give it"
        )
    stock = raw.max_stock_level
    if stock is None:
        stock = default_max_stock_level(loads["base"] + loads["depot"])
    ceiling = raw.number_of_systems + stock

    def channels(given: int | None, workshop: str) -> int:
        if given is not None:
            return given
        # a workshop no LRU reaches needs no more than the one channel every design has
        if not reaches(raw)[workshop]:
            return 1
        load = loads[workshop]
        return ceiling if math.isinf(load) else min(default_max_stock_level(load), ceiling)

    return {
        "max_stock_level": stock,
        "max_base_channels": channels(raw.max_base_channels, "base"),
        "max_depot_channels": channels(raw.max_depot_channels, "depot"),
    }


def resolve(raw: FiniteFleetRepairChannelsRawInput) -> FiniteFleetRepairChannelsInput:
    """Derive the model-ready input with every rate and time in days, and
    the bounds of a design that were left out (`default_bounds`)."""
    return FiniteFleetRepairChannelsInput(
        item_name=raw.item_name,
        number_of_systems=raw.number_of_systems,
        failure_rate=failure_rate(raw),
        share_to_base_repair=raw.share_to_base_repair,
        share_base_repair_to_depot=raw.share_base_repair_to_depot,
        base_mean_repair_time=_days(raw, "base_mean_repair_time"),
        depot_mean_repair_time=_days(raw, "depot_mean_repair_time"),
        unit_cost=raw.unit_cost,
        base_channel_cost=raw.base_channel_cost,
        depot_channel_cost=raw.depot_channel_cost,
        **default_bounds(raw),
    )
