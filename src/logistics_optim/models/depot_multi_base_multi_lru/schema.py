from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ...names import check_unique
from ..depot_multi_base_single_lru.schema import DEPOT, Approximation, Base


class LRUItem(BaseModel):
    """One LRU type: its repair, its price and where its defects arrive."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(description="Label for this LRU, used in output tables and plots.")
    unit_cost: float = Field(gt=0, description="Cost per spare unit (c_j), the same at the depot and every base.")
    mean_repair_time: float = Field(gt=0, description="Expected repair time at the depot workshop.")
    bases: list[Base] = Field(
        min_length=1, description="The arrival rate of this LRU's defects at each base; the same bases for every LRU."
    )
    max_stock_level: int = Field(
        ge=0, description="The most spares of this LRU to consider, at the depot and the bases together."
    )


class DepotMultiBaseMultiLRUInput(BaseModel):
    """Inputs for Model 10: a central depot with the only workshop, several
    bases with local stock, several independent repairable LRUs (Svanberg,
    Section 3.6). All times are in the time unit of the arrival rates."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[LRUItem] = Field(min_length=2)
    transport_time_base_to_depot: float = Field(
        ge=0, description="Time to send a defect unit of any LRU from a base to the depot (T_bd)."
    )
    transport_time_depot_to_base: float = Field(
        ge=0, description="Time to send a functioning unit of any LRU from the depot to a base (T_db)."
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
