from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator


class LRUItem(BaseModel):
    """One LRU type's parameters, same fields/units as Model 1's final schema."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(description="Label for this LRU, used in output tables and plots.")
    arrival_rate: float = Field(
        gt=0,
        description="Poisson intensity of defect arrivals (lambda_j), in units per time unit.",
    )
    mean_repair_time: float = Field(
        gt=0,
        description="Expected repair time per unit (T_j), in the same time unit as arrival_rate.",
    )
    unit_cost: float = Field(gt=0, description="Cost per spare unit (c_j).")
    max_stock_level: int = Field(
        ge=0,
        description="Highest stock level to tabulate this item's quotients up to.",
    )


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
            "Shared fleet size the LRUs are installed across, one unit of each per "
            "system. Not used by the allocation algorithm itself; with it, the "
            "table's availability column (the Aircraft Availability Model's product "
            "over the items of 1 - EBO_j(s_j) / number_of_systems), read by "
            "availability-target lookups."
        ),
    )

    @model_validator(mode="after")
    def _check_unique_item_names(self) -> SingleBaseMultiLRUInput:
        names = [item.item_name for item in self.items]
        if len(names) != len(set(names)):
            raise ValueError("item_name must be unique across items")
        return self
