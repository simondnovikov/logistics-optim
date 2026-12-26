from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ...names import check_finite_spares, check_unique
from ...pipeline_start import START_DESCRIPTION
from ..single_base_single_lru.schema import REMOVALS_COUNTED

Approximation = Literal["vari-metric", "metric"]

# the column of the depot's stock level in the result tables, so no base may be called this
DEPOT = "depot"

# the times of a model with a depot and several bases (Models 3, 5, 6, 10 and 11)
DEPOT_TURNAROUND_DESCRIPTION = (
    "Mean time from a removed unit's arrival at the depot's workshop to the shelf there, as a spare, the waits in the "
    "workshop included. Leave the transit out: the model adds it both ways, and the wait of a base while the depot has "
    "no spare (less what lateral supply saves, in a model that has it)."
)
TRANSIT_TO_DEPOT_DESCRIPTION = (
    "Mean time from the removal of a unit at a base to its arrival at the depot's workshop, any wait before it is sent "
    "included."
)
TRANSIT_TO_BASE_DESCRIPTION = (
    "Mean time from the dispatch of a spare at the depot to its arrival at the base. Leave out the base's wait while "
    "the depot has no spare: the model adds it."
)


class Base(BaseModel):
    """One base: where units are removed and spares are held locally."""

    model_config = ConfigDict(allow_inf_nan=False)

    base_name: str = Field(description="Label for this base, used in output tables and plots.")
    demand_rate: float = Field(
        gt=0,
        description=f"Poisson intensity of removals at this base (lambda_j), in units per time unit. {REMOVALS_COUNTED}",
    )


class DepotMultiBaseSingleLRUInput(BaseModel):
    """Inputs for Model 3: a central depot with the only workshop, several
    bases with local stock, one repairable LRU (Svanberg, Section 3). All
    times are in the time unit of the bases' demand rates."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(default="item", description="Label for the LRU, used in output tables and plots.")
    unit_price: float = Field(gt=0, description="Price of one spare (c), the same at the depot and every base.")
    repair_turnaround_time: float = Field(gt=0, description=f"{DEPOT_TURNAROUND_DESCRIPTION} (T_rep.)")
    transit_time_base_to_depot: float = Field(ge=0, description=f"{TRANSIT_TO_DEPOT_DESCRIPTION} (T_bd.)")
    transit_time_depot_to_base: float = Field(ge=0, description=f"{TRANSIT_TO_BASE_DESCRIPTION} (T_db.)")
    bases: list[Base] = Field(min_length=1)
    cost_cap: float = Field(gt=0, description="C^max: only solutions costing at most this are computed.")
    approximation: Approximation = Field(
        default="vari-metric",
        description=(
            "Distribution of a base's pipeline: vari-metric (negative binomial with the pipeline's mean and "
            "variance when the depot holds stock, Poisson when it does not) or metric (Poisson throughout)."
        ),
    )
    number_of_systems: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Fleet size across all bases. Not used by the computation itself; with it, the table's "
            "availability column, the expected share of systems up, 1 - E[min(B, number_of_systems)] / number_of_systems "
            "for the backorders B, read by availability-target lookups."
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
        return bases

    @model_validator(mode="after")
    def _finite_number_of_spares(self) -> DepotMultiBaseSingleLRUInput:
        check_finite_spares(self.cost_cap, [self.unit_price])
        return self
