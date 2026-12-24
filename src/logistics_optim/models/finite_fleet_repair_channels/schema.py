from pydantic import BaseModel, ConfigDict, Field

from ...pipeline_start import START_DESCRIPTION


class FiniteFleetRepairChannelsInput(BaseModel):
    """Inputs for Model 7: a finite fleet of systems, one repairable LRU per
    system, a base and a depot workshop with a finite number of repair
    channels each (Gross, Miller & Soland 1981). Symbols in parentheses are
    the source's; every rate and time is in one time unit."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(default="item", description="Label for the LRU, used in output tables and plots.")
    number_of_systems: int = Field(
        gt=0, description="Systems that should be operating (M), each with its quantity_per_system LRUs installed."
    )
    failure_rate: float = Field(
        gt=0, description="Failures per time unit of one operating system's LRUs together, all its units (mu_U)."
    )
    share_to_base_repair: float = Field(
        ge=0, le=1, description="Share of failed LRUs sent to the base workshop (alpha); the rest go to the depot."
    )
    share_base_repair_to_depot: float = Field(
        ge=0, le=1, description="Share of the LRUs repaired at the base that the base cannot fix and sends on to the depot (beta)."
    )
    base_mean_repair_time: float = Field(gt=0, description="Expected repair time in one base channel (1 / mu_B).")
    depot_mean_repair_time: float = Field(gt=0, description="Expected repair time in one depot channel (1 / mu_D).")
    unit_cost: float = Field(gt=0, description="Cost of one spare LRU (k_y).")
    base_channel_cost: float = Field(gt=0, description="Cost of one repair channel at the base (k_B).")
    depot_channel_cost: float = Field(gt=0, description="Cost of one repair channel at the depot (k_D).")
    max_stock_level: int = Field(ge=0, description="Most spares a design may hold (the bound on y).")
    max_base_channels: int = Field(gt=0, description="Most repair channels a design may have at the base (the bound on c_B).")
    max_depot_channels: int = Field(gt=0, description="Most repair channels a design may have at the depot (the bound on c_D).")
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)
