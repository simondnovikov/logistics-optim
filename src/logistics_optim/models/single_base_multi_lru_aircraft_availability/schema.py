from __future__ import annotations

from collections import Counter

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...pipeline_start import START_DESCRIPTION


class Item(BaseModel):
    """One component (LRU): Model 1's fields, and the stock it starts from."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(description="Label for this item, used in output tables and plots.")
    arrival_rate: float = Field(gt=0, description="Poisson intensity of defect arrivals over the fleet, per day.")
    mean_repair_time: float = Field(gt=0, description="Expected repair time per unit, in days.")
    unit_cost: float = Field(gt=0, description="Cost per spare unit.")
    max_stock_level: int = Field(ge=0, description="Highest stock level to tabulate this item up to.")
    stock_on_hand: int = Field(
        default=0, ge=0, description="Spares already owned; the list starts there."
    )
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)
    demand_per_flying_hour: bool = Field(
        default=False,
        description=(
            "Whether its defects come with flying hours: then its backorders fall on the subtypes by the hours "
            "they fly (use factors), otherwise by their installed units alone."
        ),
    )

    @model_validator(mode="after")
    def _starts_within_the_table(self) -> Item:
        if self.stock_on_hand > self.max_stock_level:
            raise ValueError("stock_on_hand must be at most max_stock_level")
        return self


class Subtype(BaseModel):
    """One subtype (MDS) of the aircraft type."""

    model_config = ConfigDict(allow_inf_nan=False)

    subtype_name: str = Field(description="Label for this subtype.")
    number_of_systems: int = Field(gt=0, description="Aircraft of this subtype (N(h(k))).")
    utilization_per_system: float | None = Field(
        default=None,
        gt=0,
        description="Flying hours per aircraft per day; given for every subtype or none (then use factors are 1).",
    )


class Application(BaseModel):
    """Where an item is installed: on which subtype, how many per aircraft,
    and on what share of that subtype's aircraft."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(description="The item installed.")
    subtype_name: str = Field(description="The subtype it is installed on.")
    qpa: int = Field(ge=1, description="Units installed per aircraft that carries it (a(h(k),i)).")
    application_share: float = Field(
        gt=0, le=1, description="Share of the subtype's aircraft that carry it (b(h(k),i))."
    )


class AircraftAvailabilityInput(BaseModel):
    """Inputs for Model 8: one aircraft type (O'Malley's MD), its subtypes,
    and the items installed on them. All times are in days."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[Item] = Field(min_length=1)
    subtypes: list[Subtype] = Field(min_length=1)
    applications: list[Application] = Field(min_length=1)
    cost_cap: float = Field(gt=0, description="Stop the shopping list once its cumulative cost reaches this.")

    @property
    def number_of_systems(self) -> int:
        """Aircraft of every subtype (N(h))."""
        return sum(subtype.number_of_systems for subtype in self.subtypes)

    @model_validator(mode="after")
    def _consistent(self) -> AircraftAvailabilityInput:
        items = [item.item_name for item in self.items]
        subtypes = [subtype.subtype_name for subtype in self.subtypes]
        for label, names in (("item_name", items), ("subtype_name", subtypes)):
            if len(names) != len(set(names)):
                raise ValueError(f"{label} must be unique")
        pairs = Counter((a.item_name, a.subtype_name) for a in self.applications)
        if any(count > 1 for count in pairs.values()):
            raise ValueError("an item may be applied to a subtype only once")
        if not {item for item, _ in pairs} <= set(items) or not {subtype for _, subtype in pairs} <= set(subtypes):
            raise ValueError("every application must name an item and a subtype of this input")
        if set(items) - {item for item, _ in pairs}:
            raise ValueError("every item must be applied to at least one subtype")
        if len({subtype.utilization_per_system is None for subtype in self.subtypes}) > 1:
            raise ValueError("utilization_per_system must be given for every subtype or for none")
        if self.subtypes[0].utilization_per_system is None and any(i.demand_per_flying_hour for i in self.items):
            raise ValueError("an item with demand_per_flying_hour needs utilization_per_system on every subtype")
        return self
