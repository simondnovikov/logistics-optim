"""Organization-facing input for Model 6, and its resolution into the
model-ready `DepotMultiBaseSingleLRULateralInput`.

Model 3's three sheets: `items` (the one LRU), `bases` (one row per base,
with Model 1's alternative ways of giving an arrival rate) and `settings`
(transport times, now with the lateral supply time between bases, cost
cap, fleet size), without Model 3's `approximation`: the source's bounds
are VARI-METRIC's. Each time carries its own unit; `resolve()` converts
them all to days via `logistics_optim.units` and Model 3's `resolve()`.
"""

from __future__ import annotations

from collections import Counter

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import PydanticCustomError

from logistics_optim.units import TimeUnit, convert_duration

from ..depot_multi_base_single_lru.raw_schema import (
    BaseRawInput,
    DepotMultiBaseSingleLRURawInput,
    ItemRawInput,
)
from ..depot_multi_base_single_lru.raw_schema import resolve as resolve_model_3
from ..depot_multi_base_single_lru.schema import DEPOT
from .schema import POOLED, DepotMultiBaseSingleLRULateralInput

_RESOLUTION_TIME_UNIT: TimeUnit = "day"


class DepotMultiBaseSingleLRULateralRawInput(BaseModel):
    """Raw organization input for Model 6."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[ItemRawInput] = Field(min_length=1, max_length=1)
    bases: list[BaseRawInput] = Field(min_length=2)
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
    lateral_supply_time: float = Field(
        ge=0, description="Time to send a functioning unit from one base to another, in its _unit."
    )
    lateral_supply_time_unit: TimeUnit = Field(default="day", description="Time unit of lateral_supply_time.")
    cost_cap: float | None = Field(
        default=None,
        gt=0,
        description="C^max; if omitted, the cost of enough spares to cover all pipelines with a wide margin.",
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
        if POOLED in counts:
            raise PydanticCustomError(
                "reserved_base_name", "no base may be named {name}, the pooled system's name", {"name": POOLED}
            )
        return bases

    def as_model_3(self) -> DepotMultiBaseSingleLRURawInput:
        """The same depot and bases with no lateral supply: Model 3's raw input."""
        return DepotMultiBaseSingleLRURawInput(
            **self.model_dump(exclude={"items", "bases", "lateral_supply_time", "lateral_supply_time_unit"}),
            items=self.items,
            bases=self.bases,
        )


def resolve(raw: DepotMultiBaseSingleLRULateralRawInput) -> DepotMultiBaseSingleLRULateralInput:
    """Model 3's `resolve()` of the same input (every time in days, every
    rate per day, and its defaults for `cost_cap` and `number_of_systems`),
    with the lateral supply time in days."""
    model_3 = resolve_model_3(raw.as_model_3())
    return DepotMultiBaseSingleLRULateralInput(
        **model_3.model_dump(exclude={"approximation", "bases"}),
        bases=model_3.bases,
        lateral_supply_time=convert_duration(
            raw.lateral_supply_time, from_unit=raw.lateral_supply_time_unit, to_unit=_RESOLUTION_TIME_UNIT
        ),
    )
