from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ...names import check_finite_spares, check_unique
from ...pipeline_start import START_DESCRIPTION
from ..depot_multi_base_single_lru.schema import Approximation
from ..single_base_single_lru.schema import REMOVALS_COUNTED

# the end of the LRU's repair time's description, the same in every model with SRUs (Models 4, 5 and 11)
SRU_WAIT_ADDED = (
    "The wait for a spare SRU is not in it: the model adds that, so a measured turnaround time, which has it, would "
    "count it twice. Do not enter one here."
)
LRU_REPAIR_DESCRIPTION = (
    "Mean time to repair a removed LRU, from its removal to its return to the shelf, when a spare of the SRU it needs "
    f"is in stock. {SRU_WAIT_ADDED}"
)
SRU_TURNAROUND_DESCRIPTION = (
    "Mean time from the removal of this SRU from the LRU to its return to the shelf of the same workshop as a spare. "
    "Every wait in between is in it: the model adds none."
)


class SRU(BaseModel):
    """One shop-replaceable unit (SRU) of the LRU."""

    model_config = ConfigDict(allow_inf_nan=False)

    sru_name: str = Field(description="Label for this SRU, used in output tables and plots.")
    demand_rate: float = Field(
        gt=0,
        description=(
            f"Poisson intensity of removals of this SRU (lambda_i), in units per time unit. {REMOVALS_COUNTED}"
        ),
    )
    repair_turnaround_time: float = Field(gt=0, description=f"{SRU_TURNAROUND_DESCRIPTION} (T_i.)")
    unit_price: float = Field(gt=0, description="Price of one spare of this SRU (c_i).")


class SingleBaseSingleLRUMultiSRUInput(BaseModel):
    """Inputs for Model 4: one base, one repairable LRU, of which every
    removed unit needs exactly one of several SRUs replaced (Svanberg, Section 4). The LRU's
    demand rate is the SRUs' added up. All times are in the time unit of
    the SRUs' demand rates."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(default="item", description="Label for the LRU, used in output tables and plots.")
    unit_price: float = Field(gt=0, description="Price of one spare LRU (c_0).")
    repair_turnaround_time_sru_in_stock: float = Field(
        ge=0,
        description=f"{LRU_REPAIR_DESCRIPTION} (T_0.)",
    )
    srus: list[SRU] = Field(min_length=1)
    cost_cap: float = Field(gt=0, description="C^max: only solutions costing at most this are computed.")
    approximation: Approximation = Field(
        default="vari-metric",
        description=(
            "Distribution of the number of LRUs in repair: vari-metric (negative binomial with its mean and "
            "variance when any SRU is stocked, Poisson when none is) or metric (Poisson throughout)."
        ),
    )
    number_of_systems: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Fleet size the LRU is installed across. Not used by the computation itself; with it, the table's "
            "availability column, the expected share of systems up, 1 - E[min(B, number_of_systems)] / number_of_systems "
            "for the backorders B, read by availability-target lookups."
        ),
    )
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)

    @field_validator("srus")
    @classmethod
    def _sru_names(cls, srus: list[SRU]) -> list[SRU]:
        check_unique([sru.sru_name for sru in srus], "sru_name", "SRUs")
        return srus

    @model_validator(mode="after")
    def _names_and_finite_number_of_spares(self) -> SingleBaseSingleLRUMultiSRUInput:
        # the stock_level_<name> columns of the result must differ
        if self.item_name in {sru.sru_name for sru in self.srus}:
            raise ValueError("no SRU may have the LRU's item_name")
        check_finite_spares(self.cost_cap, [self.unit_price, *(sru.unit_price for sru in self.srus)])
        return self
