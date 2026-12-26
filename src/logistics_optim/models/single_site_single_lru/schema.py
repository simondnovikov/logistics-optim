from pydantic import BaseModel, ConfigDict, Field

from ...pipeline_start import START_DESCRIPTION

# what every demand figure counts, in every model
REMOVALS_COUNTED = (
    "Every removal that sends a unit to the workshop counts, scheduled ones included, since each needs a spare."
)
# the repair time where it is all that keeps a unit off the shelf (Models 1, 2 and 8)
TURNAROUND_DESCRIPTION = (
    "Mean time from the removal of a unit to its return to the shelf as a spare. Every wait in between is in it: the "
    "model adds none."
)


class SingleSiteSingleLRUInput(BaseModel):
    """Inputs for Model 1: one site, one repairable line-replaceable unit.

    Field names follow the paper's own symbols in parentheses (Svanberg,
    Section 1).
    """

    model_config = ConfigDict(allow_inf_nan=False)

    demand_rate: float = Field(
        gt=0,
        description=f"Poisson intensity of removals (lambda), in units per time unit. {REMOVALS_COUNTED}",
    )
    repair_turnaround_time: float = Field(
        gt=0,
        description=f"{TURNAROUND_DESCRIPTION} In the same time unit as demand_rate (T).",
    )
    unit_price: float = Field(gt=0, description="Price of one spare (c).")
    max_stock_level: int = Field(
        ge=0,
        description="Highest stock level to tabulate results up to (s_max).",
    )
    item_name: str = Field(
        default="item",
        description="Label for the LRU, used in output tables and plots.",
    )
    number_of_systems: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Fleet size the LRU is installed across, one unit per system. Not used "
            "by the EBO/R/VBO recursion itself; with it, the table's availability "
            "column, the expected share of systems up, 1 - E[min(B(s), number_of_systems)] / "
            "number_of_systems, read by availability-target lookups."
        ),
    )
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)
