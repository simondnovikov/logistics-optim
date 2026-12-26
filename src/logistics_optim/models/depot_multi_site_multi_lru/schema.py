from __future__ import annotations

from collections.abc import Iterable, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ...names import check_unique, check_within_horizon
from ...pipeline_start import START_DESCRIPTION
from ..depot_multi_site_single_lru.schema import (
    DEPOT,
    DEPOT_TURNAROUND_DESCRIPTION,
    TRANSIT_TO_DEPOT_DESCRIPTION,
    TRANSIT_TO_SITE_DESCRIPTION,
    Approximation,
    Site,
)


class SiteStock(BaseModel):
    """The spares of one LRU held at one site."""

    model_config = ConfigDict(allow_inf_nan=False)

    site_name: str = Field(description="The site, one of the LRU's `sites`.")
    existing_quantity: int = Field(ge=0, description="Spares of the LRU already owned at this site.")


class LRUItem(BaseModel):
    """One LRU type: its repair, its price and where it is removed."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(description="Label for this LRU, used in output tables and plots.")
    unit_price: float = Field(gt=0, description="Price of one spare (c_j), the same at the depot and every site.")
    repair_turnaround_time: float = Field(gt=0, description=DEPOT_TURNAROUND_DESCRIPTION)
    sites: list[Site] = Field(
        min_length=1, description="The demand rate of this LRU at each site; the same sites for every LRU."
    )
    max_stock_level: int = Field(
        ge=0, description="The most spares of this LRU to consider, at the depot and the sites together."
    )
    depot_existing_quantity: int = Field(
        default=0, ge=0, description="Spares of this LRU already owned at the depot; the table starts there."
    )
    site_stocks: list[SiteStock] = Field(
        default_factory=list, description="The same at the sites; a site not listed holds none."
    )
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)

    @property
    def existing_quantity(self) -> dict[str, int]:
        """The spares already owned at the depot and at each site, by name."""
        return {DEPOT: self.depot_existing_quantity} | stock_at_sites(self.sites, self.site_stocks)

    @model_validator(mode="after")
    def _starts_within_its_curve(self) -> LRUItem:
        check_site_stocks(self.item_name, self.sites, self.site_stocks)
        check_within_horizon(self.item_name, sum(self.existing_quantity.values()), self.max_stock_level)
        return self


def stock_at_sites(sites: Sequence[Site], site_stocks: Sequence[SiteStock]) -> dict[str, int]:
    """The existing quantity at each of `sites`, by name, 0 where `site_stocks` lists none."""
    given = {row.site_name: row.existing_quantity for row in site_stocks}
    return {site.site_name: given.get(site.site_name, 0) for site in sites}


def check_site_stocks(item_name: str, sites: Sequence[Site], site_stocks: Sequence[SiteStock]) -> None:
    """`ValueError`, naming the LRU, unless each row is of another one of its `sites`."""
    names = [row.site_name for row in site_stocks]
    check_unique(names, "site_name", f"the site_stocks of {item_name}")
    unknown = set(names) - {site.site_name for site in sites}
    if unknown:
        raise ValueError(f"{item_name}: its site_stocks name {', '.join(sorted(unknown))}, not among its sites")


class DepotMultiSiteMultiLRUInput(BaseModel):
    """Inputs for Model 10: a central depot with the only workshop, several
    sites with local stock, several independent repairable LRUs (Svanberg,
    Section 3.6). All times are in the time unit of the demand rates."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[LRUItem] = Field(min_length=2)
    transit_time_site_to_depot: float = Field(
        ge=0, description=f"{TRANSIT_TO_DEPOT_DESCRIPTION} The same for every LRU (T_bd)."
    )
    transit_time_depot_to_site: float = Field(
        ge=0, description=f"{TRANSIT_TO_SITE_DESCRIPTION} The same for every LRU (T_db)."
    )
    cost_cap: float = Field(gt=0, description="C^max: no row of the table costs more than this.")
    approximation: Approximation = Field(
        default="vari-metric",
        description="Distribution of a site's pipeline, as in Model 3: vari-metric or metric.",
    )
    number_of_systems: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Fleet size across all sites, which the availability column takes to carry one unit of each LRU per "
            "system. Not used by the allocation; with it, the table has that column."
        ),
    )

    @field_validator("items")
    @classmethod
    def _names(cls, items: list[LRUItem]) -> list[LRUItem]:
        check_unique([item.item_name for item in items], "item_name", "items")
        sites = [site.site_name for site in items[0].sites]
        check_unique(sites, "site_name", "sites")
        if DEPOT in sites:
            raise ValueError(f"no site may be named {DEPOT!r}, the name of the depot's columns")
        for item in items:
            if [site.site_name for site in item.sites] != sites:
                raise ValueError(f"{item.item_name}: its sites must be those of {items[0].item_name}, in the same order")
        for (item_name, site_name), other in shared_stock_columns([item.item_name for item in items], sites).items():
            raise ValueError(shared_column_message((item_name, site_name), other))
        return items


def stock_column(item_name: str, location: str) -> str:
    """The column of an LRU's stock at the depot or at a site."""
    return f"stock_level_{item_name}_{location}"


Stock = tuple[str, str]


def shared_stock_columns(item_names: Iterable[str], site_names: Iterable[str]) -> dict[Stock, Stock]:
    """The stocks, (LRU, location), whose `stock_column` is also another's,
    with that other one: LRU `a_b` at `c`, and `a` at `b_c`."""
    names = list(item_names)
    locations = {DEPOT: None} | dict.fromkeys(site_names)
    given = set(names)
    shared = {}
    for name in names:
        cuts = [k for k, character in enumerate(name) if character == "_" and name[:k] in given]
        for k in cuts:
            for location in locations:
                if (rest := f"{name[k + 1:]}_{location}") in locations:
                    shared[name, location] = (name[:k], rest)
    return shared


def shared_column_message(stock: Stock, other: Stock) -> str:
    return (
        f"{stock[0]} at {stock[1]} and {other[0]} at {other[1]} would share the result's column "
        f"{stock_column(*stock)}; rename the LRU or the site"
    )
