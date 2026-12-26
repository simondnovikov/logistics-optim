from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ...names import check_finite_spares, check_unique
from ...pipeline_start import START_DESCRIPTION

Approximation = Literal["vari-metric", "metric"]

# the column of the depot's stock level in the result tables, so no base may be called this
DEPOT = "depot"


class Base(BaseModel):
    """One base: where defects arrive and spares are held locally."""

    model_config = ConfigDict(allow_inf_nan=False)

    base_name: str = Field(description="Label for this base, used in output tables and plots.")
    arrival_rate: float = Field(
        gt=0, description="Poisson intensity of defect arrivals at this base (lambda_j), in units per time unit."
    )


class DepotMultiBaseSingleLRUInput(BaseModel):
    """Inputs for Model 3: a central depot with the only workshop, several
    bases with local stock, one repairable LRU (Svanberg, Section 3). All
    times are in the time unit of the bases' arrival rates."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(default="item", description="Label for the LRU, used in output tables and plots.")
    unit_price: float = Field(gt=0, description="Price of one spare (c), the same at the depot and every base.")
    mean_repair_time: float = Field(gt=0, description="Expected repair time at the depot workshop (T_rep).")
    transport_time_base_to_depot: float = Field(
        ge=0, description="Time to send a defect unit from a base to the depot (T_bd)."
    )
    transport_time_depot_to_base: float = Field(
        ge=0, description="Time to send a functioning unit from the depot to a base (T_db)."
    )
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
