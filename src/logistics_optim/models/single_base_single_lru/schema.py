from pydantic import BaseModel, ConfigDict, Field

from ...pipeline_start import START_DESCRIPTION


class SingleBaseSingleLRUInput(BaseModel):
    """Inputs for Model 1: one base, one repairable line-replaceable unit.

    Field names follow the paper's own symbols in parentheses (Svanberg,
    Section 1).
    """

    model_config = ConfigDict(allow_inf_nan=False)

    arrival_rate: float = Field(
        gt=0,
        description="Poisson intensity of defect arrivals (lambda), in units per time unit.",
    )
    mean_repair_time: float = Field(
        gt=0,
        description="Expected repair time per unit (T), in the same time unit as arrival_rate.",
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
