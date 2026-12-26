from __future__ import annotations

from collections.abc import Iterable, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ...names import check_unique, check_within_horizon
from ...pipeline_start import START_DESCRIPTION
from ..depot_multi_base_single_lru.schema import (
    DEPOT,
    DEPOT_TURNAROUND_DESCRIPTION,
    TRANSIT_TO_BASE_DESCRIPTION,
    TRANSIT_TO_DEPOT_DESCRIPTION,
    Approximation,
    Base,
)


class BaseStock(BaseModel):
    """The spares of one LRU held at one base."""

    model_config = ConfigDict(allow_inf_nan=False)

    base_name: str = Field(description="The base, one of the LRU's `bases`.")
    existing_quantity: int = Field(ge=0, description="Spares of the LRU already owned at this base.")


class LRUItem(BaseModel):
    """One LRU type: its repair, its price and where it is removed."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(description="Label for this LRU, used in output tables and plots.")
    unit_price: float = Field(gt=0, description="Price of one spare (c_j), the same at the depot and every base.")
    repair_turnaround_time: float = Field(gt=0, description=DEPOT_TURNAROUND_DESCRIPTION)
    bases: list[Base] = Field(
        min_length=1, description="The demand rate of this LRU at each base; the same bases for every LRU."
    )
    max_stock_level: int = Field(
        ge=0, description="The most spares of this LRU to consider, at the depot and the bases together."
    )
    depot_existing_quantity: int = Field(
        default=0, ge=0, description="Spares of this LRU already owned at the depot; the table starts there."
    )
    base_stocks: list[BaseStock] = Field(
        default_factory=list, description="The same at the bases; a base not listed holds none."
    )
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)

    @property
    def existing_quantity(self) -> dict[str, int]:
        """The spares already owned at the depot and at each base, by name."""
        return {DEPOT: self.depot_existing_quantity} | stock_at_bases(self.bases, self.base_stocks)

    @model_validator(mode="after")
    def _starts_within_its_curve(self) -> LRUItem:
        check_base_stocks(self.item_name, self.bases, self.base_stocks)
        check_within_horizon(self.item_name, sum(self.existing_quantity.values()), self.max_stock_level)
        return self


def stock_at_bases(bases: Sequence[Base], base_stocks: Sequence[BaseStock]) -> dict[str, int]:
    """The existing quantity at each of `bases`, by name, 0 where `base_stocks` lists none."""
    given = {row.base_name: row.existing_quantity for row in base_stocks}
    return {base.base_name: given.get(base.base_name, 0) for base in bases}


def check_base_stocks(item_name: str, bases: Sequence[Base], base_stocks: Sequence[BaseStock]) -> None:
    """`ValueError`, naming the LRU, unless each row is of another one of its `bases`."""
    names = [row.base_name for row in base_stocks]
    check_unique(names, "base_name", f"the base_stocks of {item_name}")
    unknown = set(names) - {base.base_name for base in bases}
    if unknown:
        raise ValueError(f"{item_name}: its base_stocks name {', '.join(sorted(unknown))}, not among its bases")


class DepotMultiBaseMultiLRUInput(BaseModel):
    """Inputs for Model 10: a central depot with the only workshop, several
    bases with local stock, several independent repairable LRUs (Svanberg,
    Section 3.6). All times are in the time unit of the demand rates."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[LRUItem] = Field(min_length=2)
    transit_time_base_to_depot: float = Field(
        ge=0, description=f"{TRANSIT_TO_DEPOT_DESCRIPTION} The same for every LRU (T_bd)."
    )
    transit_time_depot_to_base: float = Field(
        ge=0, description=f"{TRANSIT_TO_BASE_DESCRIPTION} The same for every LRU (T_db)."
    )
    cost_cap: float = Field(gt=0, description="C^max: no row of the table costs more than this.")
    approximation: Approximation = Field(
        default="vari-metric",
        description="Distribution of a base's pipeline, as in Model 3: vari-metric or metric.",
    )
    number_of_systems: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Fleet size across all bases, which the availability column takes to carry one unit of each LRU per "
            "system. Not used by the allocation; with it, the table has that column."
        ),
    )

    @field_validator("items")
    @classmethod
    def _names(cls, items: list[LRUItem]) -> list[LRUItem]:
        check_unique([item.item_name for item in items], "item_name", "items")
        bases = [base.base_name for base in items[0].bases]
        check_unique(bases, "base_name", "bases")
        if DEPOT in bases:
            raise ValueError(f"no base may be named {DEPOT!r}, the name of the depot's columns")
        for item in items:
            if [base.base_name for base in item.bases] != bases:
                raise ValueError(f"{item.item_name}: its bases must be those of {items[0].item_name}, in the same order")
        for (item_name, base_name), other in shared_stock_columns([item.item_name for item in items], bases).items():
            raise ValueError(shared_column_message((item_name, base_name), other))
        return items


def stock_column(item_name: str, location: str) -> str:
    """The column of an LRU's stock at the depot or at a base."""
    return f"stock_level_{item_name}_{location}"


Stock = tuple[str, str]


def shared_stock_columns(item_names: Iterable[str], base_names: Iterable[str]) -> dict[Stock, Stock]:
    """The stocks, (LRU, location), whose `stock_column` is also another's,
    with that other one: LRU `a_b` at `c`, and `a` at `b_c`."""
    names = list(item_names)
    locations = {DEPOT: None} | dict.fromkeys(base_names)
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
        f"{stock_column(*stock)}; rename the LRU or the base"
    )
