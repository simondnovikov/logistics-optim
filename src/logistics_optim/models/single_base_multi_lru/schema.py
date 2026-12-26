from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...names import check_unique, check_within_horizon
from ...pipeline_start import START_DESCRIPTION
from ..single_base_single_lru.schema import REMOVALS_COUNTED, TURNAROUND_DESCRIPTION


class LRUItem(BaseModel):
    """One LRU type's parameters, same fields/units as Model 1's final schema."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(description="Label for this LRU, used in output tables and plots.")
    demand_rate: float = Field(
        gt=0,
        description=f"Poisson intensity of removals (lambda_j), in units per time unit. {REMOVALS_COUNTED}",
    )
    repair_turnaround_time: float = Field(
        gt=0,
        description=f"{TURNAROUND_DESCRIPTION} In the same time unit as demand_rate (T_j).",
    )
    unit_price: float = Field(gt=0, description="Price of one spare (c_j).")
    max_stock_level: int = Field(
        ge=0,
        description="Highest stock level to tabulate this item's quotients up to.",
    )
    existing_quantity: int = Field(default=0, ge=0, description="Spares already owned; the table starts there.")
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)

    @model_validator(mode="after")
    def _starts_within_its_table(self) -> LRUItem:
        check_within_horizon(self.item_name, self.existing_quantity, self.max_stock_level)
        return self


class SingleBaseMultiLRUInput(BaseModel):
    """Inputs for Model 2: one base, several independent repairable LRUs.

    See Svanberg, Section 2. Model 1 is the n=1
    degenerate case; use it directly for a single item.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[LRUItem] = Field(min_length=2)
    cost_cap: float = Field(
        gt=0,
        description="C^max: stop the marginal allocation algorithm once cumulative cost reaches this.",
    )
    number_of_systems: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Shared fleet size the LRUs are installed across, which the availability "
            "column takes to carry one unit of each per system. Not used by the allocation algorithm itself; with it, the "
            "table's availability column (the Aircraft Availability Model's product "
            "over the items of 1 - EBO_j(s_j) / number_of_systems), read by "
            "availability-target lookups."
        ),
    )

    @model_validator(mode="after")
    def _check_unique_item_names(self) -> SingleBaseMultiLRUInput:
        check_unique([item.item_name for item in self.items], "item_name", "items")
        return self
