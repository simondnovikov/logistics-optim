"""Organization-facing input for Model 6, and its resolution into the
model-ready `DepotMultiBaseSingleLRULateralInput`.

Model 3's three sheets: `items` (the one LRU), `bases` (one row per base,
with Model 1's alternative ways of giving a demand rate) and `settings`
(transit times, now with the lateral transit time between bases, cost
cap, fleet size), without Model 3's `approximation`: the source's bounds
are VARI-METRIC's. Each time carries its own unit; `resolve()` converts
them all to days via `logistics_optim.units` and Model 3's `resolve()`.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from logistics_optim.names import refuse_repeated, refuse_reserved
from logistics_optim.units import TimeUnit, days

from ..depot_multi_base_single_lru.raw_schema import (
    BaseRawInput,
    DepotMultiBaseSingleLRURawInput,
    ItemRawInput,
)
from ..depot_multi_base_single_lru.raw_schema import resolve as resolve_model_3
from ..depot_multi_base_single_lru.schema import (
    DEPOT,
    TRANSIT_TO_BASE_DESCRIPTION,
    TRANSIT_TO_DEPOT_DESCRIPTION,
)
from .schema import (
    LATERAL_TRANSIT_DESCRIPTION,
    POOLED,
    DepotMultiBaseSingleLRULateralInput,
)


class DepotMultiBaseSingleLRULateralRawInput(BaseModel):
    """Raw organization input for Model 6."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[ItemRawInput] = Field(min_length=1, max_length=1)
    bases: list[BaseRawInput] = Field(min_length=2)
    transit_time_base_to_depot: float = Field(
        ge=0, description=f"{TRANSIT_TO_DEPOT_DESCRIPTION} In its _unit."
    )
    transit_time_base_to_depot_unit: TimeUnit = Field(
        default="day", description="Time unit of transit_time_base_to_depot."
    )
    transit_time_depot_to_base: float = Field(
        ge=0, description=f"{TRANSIT_TO_BASE_DESCRIPTION} In its _unit."
    )
    transit_time_depot_to_base_unit: TimeUnit = Field(
        default="day", description="Time unit of transit_time_depot_to_base."
    )
    lateral_transit_time: float = Field(
        ge=0, description=f"{LATERAL_TRANSIT_DESCRIPTION} In its _unit."
    )
    lateral_transit_time_unit: TimeUnit = Field(default="day", description="Time unit of lateral_transit_time.")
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
        names = [base.base_name for base in bases]
        refuse_repeated(names, "base_name", "bases")
        refuse_reserved(names, "base_name", "base", {DEPOT: "depot", POOLED: "pooled system"})
        return bases

    def as_model_3(self) -> DepotMultiBaseSingleLRURawInput:
        """The same depot and bases with no lateral supply: Model 3's raw input."""
        return DepotMultiBaseSingleLRURawInput(
            **self.model_dump(exclude={"items", "bases", "lateral_transit_time", "lateral_transit_time_unit"}),
            items=self.items,
            bases=self.bases,
        )


def resolve(raw: DepotMultiBaseSingleLRULateralRawInput) -> DepotMultiBaseSingleLRULateralInput:
    """Model 3's `resolve()` of the same input (every time in days, every
    rate per day, and its defaults for `cost_cap` and `number_of_systems`),
    with the lateral transit time in days."""
    model_3 = resolve_model_3(raw.as_model_3())
    return DepotMultiBaseSingleLRULateralInput(
        **model_3.model_dump(exclude={"approximation", "bases"}),
        bases=model_3.bases,
        lateral_transit_time=days(raw.lateral_transit_time, raw.lateral_transit_time_unit),
    )
