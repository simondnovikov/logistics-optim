from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ...names import check_finite_spares, check_unique
from ...pipeline_start import START_DESCRIPTION
from ..depot_multi_base_single_lru.schema import (
    DEPOT,
    DEPOT_TURNAROUND_DESCRIPTION,
    TRANSIT_TO_BASE_DESCRIPTION,
    TRANSIT_TO_DEPOT_DESCRIPTION,
    Base,
    DepotMultiBaseSingleLRUInput,
)

# the label of the pooled system's pipeline in the checks, so no base may be called this
POOLED = "pooled system"

LATERAL_TRANSIT_DESCRIPTION = "Mean time from the dispatch of a spare at another base to its arrival at the base that lacks it."


class DepotMultiBaseSingleLRULateralInput(BaseModel):
    """Inputs for Model 6: Model 3's central depot with the only workshop
    and several bases holding stock of one repairable LRU, where a base
    with a backorder is supplied by another base that has stock (Sherbrooke
    1988). Every time is in days and every rate per day: the source's
    interpolation parameter is a regression fitted in days."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(default="item", description="Label for the LRU, used in output tables and plots.")
    unit_price: float = Field(gt=0, description="Price of one spare (c), the same at the depot and every base.")
    repair_turnaround_time: float = Field(gt=0, description=f"{DEPOT_TURNAROUND_DESCRIPTION} In days.")
    transit_time_base_to_depot: float = Field(
        ge=0, description=f"{TRANSIT_TO_DEPOT_DESCRIPTION} In days."
    )
    transit_time_depot_to_base: float = Field(
        ge=0, description=f"{TRANSIT_TO_BASE_DESCRIPTION} In days: the order and shipping time S."
    )
    lateral_transit_time: float = Field(
        ge=0, description=f"{LATERAL_TRANSIT_DESCRIPTION} In days: the lateral transit time T."
    )
    bases: list[Base] = Field(min_length=2, description="At least two bases, demand rates per day.")
    cost_cap: float = Field(gt=0, description="C^max: only solutions costing at most this are computed.")
    number_of_systems: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Fleet size across all bases. Not used by the computation of expected backorders, only for "
            "availability = 1 - expected backorders / number_of_systems."
        ),
    )
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)

    @field_validator("bases")
    @classmethod
    def _base_names(cls, bases: list[Base]) -> list[Base]:
        names = [base.base_name for base in bases]
        check_unique(names, "base_name", "bases")
        if DEPOT in names:
            raise ValueError(f"no base may be named {DEPOT!r}, the name of the depot's column")
        if POOLED in names:
            raise ValueError(f"no base may be named {POOLED!r}, the name of the pooled system")
        return bases

    @model_validator(mode="after")
    def _finite_number_of_spares(self) -> DepotMultiBaseSingleLRULateralInput:
        check_finite_spares(self.cost_cap, [self.unit_price])
        return self

    def as_model_3(self) -> DepotMultiBaseSingleLRUInput:
        """The same depot and bases with no lateral supply, under VARI-METRIC: Model 3's input."""
        # not validated again: an input built with model_copy(update=...) is taken as it is
        return DepotMultiBaseSingleLRUInput.model_construct(
            item_name=self.item_name,
            unit_price=self.unit_price,
            repair_turnaround_time=self.repair_turnaround_time,
            transit_time_base_to_depot=self.transit_time_base_to_depot,
            transit_time_depot_to_base=self.transit_time_depot_to_base,
            bases=self.bases,
            cost_cap=self.cost_cap,
            approximation="vari-metric",
            number_of_systems=self.number_of_systems,
            start_at_pipeline_mean=self.start_at_pipeline_mean,
        )
