from pydantic import BaseModel, ConfigDict, Field

from ..single_site_single_lru.schema import REMOVALS_COUNTED

# one unit's time in one channel, for the site's workshop and the depot's
CHANNEL_TIME_DESCRIPTION = (
    "from the start of its repair to its end. The model adds the wait for a free channel, so a measured turnaround time, "
    "which has that wait in it, is not this figure; the model has no transit time"
)


class FiniteFleetRepairChannelsInput(BaseModel):
    """Inputs for Model 7: a finite fleet of systems, one repairable LRU per
    system, a site and a depot workshop with a finite number of repair
    channels each (Gross, Miller & Soland 1981). Symbols in parentheses are
    the source's; every rate and time is in one time unit."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(default="item", description="Label for the LRU, used in output tables and plots.")
    number_of_systems: int = Field(
        gt=0, description="Systems that should be operating (M), each with its quantity_per_system LRUs installed."
    )
    demand_rate_per_system: float = Field(
        gt=0,
        description=(
            "Removals per time unit of one operating system's LRUs together, all its units (mu_U). "
            f"{REMOVALS_COUNTED}"
        ),
    )
    share_to_site_repair: float = Field(
        ge=0, le=1, description="Share of removed LRUs sent to the site workshop (alpha); the rest go to the depot."
    )
    share_site_repair_to_depot: float = Field(
        ge=0, le=1, description="Share of the LRUs repaired at the site that the site cannot fix and sends on to the depot (beta)."
    )
    site_mean_repair_time: float = Field(
        gt=0, description=f"Mean time of one LRU in one site repair channel, {CHANNEL_TIME_DESCRIPTION} (1 / mu_B)."
    )
    depot_mean_repair_time: float = Field(
        gt=0, description=f"Mean time of one LRU in one depot repair channel, {CHANNEL_TIME_DESCRIPTION} (1 / mu_D)."
    )
    unit_price: float = Field(gt=0, description="Price of one spare LRU (k_y).")
    site_channel_cost: float = Field(gt=0, description="Cost of one repair channel at the site (k_B).")
    depot_channel_cost: float = Field(gt=0, description="Cost of one repair channel at the depot (k_D).")
    max_stock_level: int = Field(ge=0, description="Most spares a design may hold (the bound on y).")
    max_site_channels: int = Field(gt=0, description="Most repair channels a design may have at the site (the bound on c_B).")
    max_depot_channels: int = Field(gt=0, description="Most repair channels a design may have at the depot (the bound on c_D).")
