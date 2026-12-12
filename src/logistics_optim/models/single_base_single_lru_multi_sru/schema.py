from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..depot_multi_base_single_lru.schema import Approximation


class SRU(BaseModel):
    """One shop-replaceable unit (SRU) of the LRU."""

    model_config = ConfigDict(allow_inf_nan=False)

    sru_name: str = Field(description="Label for this SRU, used in output tables and plots.")
    arrival_rate: float = Field(
        gt=0, description="Poisson intensity of defects of this SRU (lambda_i), in units per time unit."
    )
    mean_repair_time: float = Field(gt=0, description="Expected repair time of a defect unit of this SRU (T_i).")
    unit_cost: float = Field(gt=0, description="Cost per spare unit of this SRU (c_i).")


class SingleBaseSingleLRUMultiSRUInput(BaseModel):
    """Inputs for Model 4: one base, one repairable LRU whose every defect
    is in exactly one of several SRUs (Svanberg, Section 4). The LRU's
    arrival rate is the SRUs' added up. All times are in the time unit of
    the SRUs' arrival rates."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(default="item", description="Label for the LRU, used in output tables and plots.")
    unit_cost: float = Field(gt=0, description="Cost per spare LRU (c_0).")
    mean_repair_time: float = Field(
        ge=0,
        description=(
            "Time to repair a defect LRU when a spare of the SRU it needs is in stock (T_0): finding and "
            "removing the defect SRU, then fitting a spare and testing."
        ),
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

    @field_validator("srus")
    @classmethod
    def _sru_names(cls, srus: list[SRU]) -> list[SRU]:
        names = [sru.sru_name for sru in srus]
        if len(names) != len(set(names)):
            raise ValueError("sru_name must be unique across SRUs")
        return srus

    @model_validator(mode="after")
    def _names_and_finite_number_of_spares(self) -> SingleBaseSingleLRUMultiSRUInput:
        # the stock_level_<name> columns of the result must differ
        if self.item_name in {sru.sru_name for sru in self.srus}:
            raise ValueError("no SRU may have the LRU's item_name")
        for unit_cost in [self.unit_cost, *(sru.unit_cost for sru in self.srus)]:
            if not math.isfinite(self.cost_cap / unit_cost):
                raise ValueError("cost_cap / unit_cost is not a finite number")
        return self
