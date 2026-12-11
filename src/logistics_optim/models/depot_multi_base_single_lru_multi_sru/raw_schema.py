"""Organization-facing input for Model 5, and its resolution into the
model-ready `DepotMultiBaseSingleLRUMultiSRUInput`.

Four sheets: `items` (the one LRU: name, cost, repair time at the depot),
`bases` (Model 3's: one row per base, with Model 1's alternative ways of
giving an arrival rate, and the price of a spare there), `srus` (Model
4's: one row per SRU, its arrival rate given directly or as its share of
the LRU's) and `settings` (transport times, the price of a spare LRU at
the depot, cost cap, fleet size). A price left blank at the depot or at a
base is the item's `unit_cost`. Each time carries its own unit;
`resolve()` converts them all via `logistics_optim.units`.
"""

from __future__ import annotations

import math
from collections import Counter

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator
from pydantic_core import PydanticCustomError

from logistics_optim.input_paths import complete_path
from logistics_optim.units import TimeUnit, convert_duration

from ..depot_multi_base_single_lru.raw_schema import BaseRawInput as _Model3BaseRawInput
from ..depot_multi_base_single_lru.schema import DEPOT
from ..single_base_single_lru.compute import default_max_stock_level
from ..single_base_single_lru.raw_schema import arrival_rate_from_path
from ..single_base_single_lru_multi_sru.raw_schema import (
    SRURawInput as _Model4SRURawInput,
)
from .schema import DepotMultiBaseSingleLRUMultiSRUInput

_RESOLUTION_TIME_UNIT: TimeUnit = "day"


class ItemRawInput(BaseModel):
    """The one LRU, as a row of the `items` sheet."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(default="item", description="Label used in output tables and plots.")
    unit_cost: float = Field(
        gt=0,
        description=(
            "Cost per spare LRU, at the depot and at every base, except where depot_unit_cost on settings or a "
            "base's unit_cost gives another."
        ),
    )
    mean_repair_time: float = Field(
        ge=0,
        description=(
            "Time to repair a defect LRU at the depot workshop when a spare of the SRU it needs is in stock, in "
            "mean_repair_time_unit; may be 0."
        ),
    )
    mean_repair_time_unit: TimeUnit = Field(default="day", description="Time unit of mean_repair_time.")


class BaseRawInput(_Model3BaseRawInput):
    """One base, as a row of the `bases` sheet: Model 3's, with the price of
    a spare LRU held there."""

    unit_cost: float | None = Field(
        default=None, gt=0, description="Cost per spare LRU held at this base; if omitted, the item's unit_cost."
    )


class SRURawInput(_Model4SRURawInput):
    """One SRU, as a row of the `srus` sheet: Model 4's, with the LRU's
    arrival rate, which a share is of, being the bases' added up."""

    share_of_lru_failures: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description="Fraction of the LRU's defects that are in this SRU; the LRU's rate is the bases' added up.",
    )


class DepotMultiBaseSingleLRUMultiSRURawInput(BaseModel):
    """Raw organization input for Model 5."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[ItemRawInput] = Field(min_length=1, max_length=1)
    bases: list[BaseRawInput] = Field(min_length=1)
    srus: list[SRURawInput] = Field(min_length=1)
    transport_time_base_to_depot: float = Field(
        ge=0, description="Time to send a defect LRU from a base to the depot, in its _unit."
    )
    transport_time_base_to_depot_unit: TimeUnit = Field(
        default="day", description="Time unit of transport_time_base_to_depot."
    )
    transport_time_depot_to_base: float = Field(
        ge=0, description="Time to send a functioning LRU from the depot to a base, in its _unit."
    )
    transport_time_depot_to_base_unit: TimeUnit = Field(
        default="day", description="Time unit of transport_time_depot_to_base."
    )
    depot_unit_cost: float | None = Field(
        default=None, gt=0, description="Cost per spare LRU held at the depot; if omitted, the item's unit_cost."
    )
    cost_cap: float | None = Field(
        default=None,
        gt=0,
        description=(
            "C^max; if omitted, the cost of enough spare LRUs, at the dearest place, to cover all pipelines with "
            "no stock."
        ),
    )
    number_of_systems: int | None = Field(
        default=None,
        gt=0,
        description="Fleet size across all bases, for availability targets; if omitted, the bases' added up.",
    )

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

    @field_validator("srus")
    @classmethod
    def _sru_names(cls, srus: list[SRURawInput], info: ValidationInfo) -> list[SRURawInput]:
        counts = Counter(sru.sru_name for sru in srus)
        repeated = sorted(name for name, count in counts.items() if count > 1)
        if repeated:
            raise PydanticCustomError(
                "repeated_sru_name",
                "sru_name must differ between SRUs; repeated: {names}",
                {"names": ", ".join(repeated)},
            )
        if DEPOT in counts:
            raise PydanticCustomError("reserved_sru_name", "no SRU may be named {name}, the depot's name", {"name": DEPOT})
        bases = info.data.get("bases")
        shared = sorted(set(counts) & {base.base_name for base in bases or []})
        if shared:
            raise PydanticCustomError(
                "sru_named_as_base", "no SRU may have a base's name; shared: {names}", {"names": ", ".join(shared)}
            )
        return srus


def _days(value: float, unit: TimeUnit) -> float:
    return convert_duration(value, from_unit=unit, to_unit=_RESOLUTION_TIME_UNIT)


def resolve(raw: DepotMultiBaseSingleLRUMultiSRURawInput) -> DepotMultiBaseSingleLRUMultiSRUInput:
    """Derive the model-ready input with every rate and time in days. A
    price of a spare LRU left blank at the depot or at a base is the
    item's `unit_cost`. An SRU's share is of the bases' arrival rates added up. If omitted,
    `cost_cap` is the cost of Model 1's default horizon of spare LRUs for
    the whole fleet's pipeline with no stock anywhere, each at the dearest
    price of a spare LRU, and
    `number_of_systems` the bases' added up when each base gives one."""
    (item,) = raw.items
    base_rates = [arrival_rate_from_path(base.as_model_1(), complete_path(base, "arrival_rate")) for base in raw.bases]
    lru_rate = math.fsum(base_rates)
    sru_rates = [sru.arrival_rate_per_day(complete_path(sru, "arrival_rate"), lru_rate) for sru in raw.srus]
    sru_times = [_days(sru.mean_repair_time, sru.mean_repair_time_unit) for sru in raw.srus]
    mean_repair_time = _days(item.mean_repair_time, item.mean_repair_time_unit)
    to_depot = _days(raw.transport_time_base_to_depot, raw.transport_time_base_to_depot_unit)
    to_base = _days(raw.transport_time_depot_to_base, raw.transport_time_depot_to_base_unit)

    fleet_pipeline = lru_rate * (to_base + to_depot + mean_repair_time) + math.fsum(
        rate * time for rate, time in zip(sru_rates, sru_times, strict=True)
    )
    if not math.isfinite(fleet_pipeline):
        raise ValueError(
            f"{item.item_name}: the arrival rates times the transport and repair times are not a finite number once "
            "converted to a common time unit"
        )
    depot_unit_cost = item.unit_cost if raw.depot_unit_cost is None else raw.depot_unit_cost
    base_unit_costs = [item.unit_cost if base.unit_cost is None else base.unit_cost for base in raw.bases]
    cost_cap = raw.cost_cap
    if cost_cap is None:
        cost_cap = max(depot_unit_cost, *base_unit_costs) * default_max_stock_level(fleet_pipeline)
    number_of_systems = raw.number_of_systems
    if number_of_systems is None and all(base.number_of_systems is not None for base in raw.bases):
        number_of_systems = sum(base.number_of_systems for base in raw.bases)

    return DepotMultiBaseSingleLRUMultiSRUInput(
        item_name=item.item_name,
        depot_unit_cost=depot_unit_cost,
        mean_repair_time=mean_repair_time,
        transport_time_base_to_depot=to_depot,
        transport_time_depot_to_base=to_base,
        bases=[
            {"base_name": base.base_name, "arrival_rate": rate, "unit_cost": unit_cost}
            for base, rate, unit_cost in zip(raw.bases, base_rates, base_unit_costs, strict=True)
        ],
        srus=[
            {"sru_name": sru.sru_name, "arrival_rate": rate, "mean_repair_time": time, "unit_cost": sru.unit_cost}
            for sru, rate, time in zip(raw.srus, sru_rates, sru_times, strict=True)
        ],
        cost_cap=cost_cap,
        number_of_systems=number_of_systems,
    )
