from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ...names import check_finite_spares, check_unique
from ...pipeline_start import START_DESCRIPTION
from ..depot_multi_base_single_lru.schema import (
    DEPOT,
    TRANSIT_TO_BASE_DESCRIPTION,
    TRANSIT_TO_DEPOT_DESCRIPTION,
)
from ..depot_multi_base_single_lru.schema import Base as _Model3Base
from ..single_base_single_lru_multi_sru.schema import SRU, SRU_WAIT_ADDED

# of Model 11 too
DEPOT_LRU_REPAIR_DESCRIPTION = (
    "Mean time to repair a removed LRU at the depot's workshop, from its arrival there to the shelf, when a spare of the "
    f"SRU it needs is in stock. {SRU_WAIT_ADDED} The model also adds the transit both ways and the wait of a base while "
    "the depot has no spare LRU."
)


class Base(_Model3Base):
    """One base: Model 3's, with its own price of a spare LRU."""

    unit_price: float = Field(gt=0, description="Price of one spare LRU held at this base (c_0j).")


class DepotMultiBaseSingleLRUMultiSRUInput(BaseModel):
    """Inputs for Model 5: a central depot with the only workshop and stock
    of the LRU and its SRUs, several bases with local stock of the LRU, one
    repairable LRU, of which every removed unit needs exactly one of several
    SRUs replaced (Svanberg, Section 5). The LRU's demand rate at the workshop is the
    bases' added up. All times are in the time unit of the demand rates."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(default="item", description="Label for the LRU, used in output tables and plots.")
    depot_unit_price: float = Field(gt=0, description="Price of one spare LRU held at the depot (c_00).")
    repair_turnaround_time_sru_in_stock: float = Field(
        ge=0,
        description=f"{DEPOT_LRU_REPAIR_DESCRIPTION} (T_rep.)",
    )
    transit_time_base_to_depot: float = Field(ge=0, description=f"{TRANSIT_TO_DEPOT_DESCRIPTION} (T_bd.)")
    transit_time_depot_to_base: float = Field(ge=0, description=f"{TRANSIT_TO_BASE_DESCRIPTION} (T_db.)")
    bases: list[Base] = Field(min_length=1)
    srus: list[SRU] = Field(min_length=1)
    cost_cap: float = Field(gt=0, description="C^max: only solutions costing at most this are computed.")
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

    @field_validator("srus")
    @classmethod
    def _sru_names(cls, srus: list[SRU]) -> list[SRU]:
        names = [sru.sru_name for sru in srus]
        check_unique(names, "sru_name", "SRUs")
        if DEPOT in names:
            raise ValueError(f"no SRU may be named {DEPOT!r}, the name of the depot's column")
        return srus

    @model_validator(mode="after")
    def _names_and_finite_number_of_spares(self) -> DepotMultiBaseSingleLRUMultiSRUInput:
        # the stock_level_<name> columns of the result must differ
        if {base.base_name for base in self.bases} & {sru.sru_name for sru in self.srus}:
            raise ValueError("no SRU may have a base's name")
        prices = [
            self.depot_unit_price,
            *(base.unit_price for base in self.bases),
            *(sru.unit_price for sru in self.srus),
        ]
        check_finite_spares(self.cost_cap, prices)
        return self
