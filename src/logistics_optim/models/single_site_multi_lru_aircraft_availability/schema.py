from __future__ import annotations

from collections import Counter

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...pipeline_start import START_DESCRIPTION
from ..single_site_single_lru.schema import REMOVALS_COUNTED, TURNAROUND_DESCRIPTION


class Item(BaseModel):
    """One component (LRU): Model 1's fields, and the stock it starts from."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(description="Label for this item, used in output tables and plots.")
    demand_rate: float = Field(
        gt=0, description=f"Poisson intensity of removals over the fleet, per day. {REMOVALS_COUNTED}"
    )
    repair_turnaround_time: float = Field(gt=0, description=f"{TURNAROUND_DESCRIPTION} In days.")
    unit_price: float = Field(gt=0, description="Price of one spare.")
    max_stock_level: int = Field(ge=0, description="Highest stock level to tabulate this item up to.")
    existing_quantity: int = Field(
        default=0, ge=0, description="Spares already owned; the list starts there."
    )
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)
    demand_per_operating_hour: bool = Field(
        default=False,
        description=(
            "Whether its removals come with operating hours: then its backorders fall on the product variants by the "
            "hours they operate (use factors), otherwise by their installed units alone."
        ),
    )

    @model_validator(mode="after")
    def _starts_within_the_table(self) -> Item:
        if self.existing_quantity > self.max_stock_level:
            raise ValueError("existing_quantity must be at most max_stock_level")
        return self


class ProductVariant(BaseModel):
    """One product variant (MDS) of the aircraft type."""

    model_config = ConfigDict(allow_inf_nan=False)

    product_variant_name: str = Field(description="Label for this product variant.")
    number_of_systems: int = Field(gt=0, description="Aircraft of this product variant (N(h(k))).")
    operating_hours_per_system: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Operating hours per aircraft per day; given for every product variant or none (then use factors are 1)."
        ),
    )


class Application(BaseModel):
    """Where an item is installed: on which product variant, how many per aircraft,
    and on what share of that product variant's aircraft."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(description="The item installed.")
    product_variant_name: str = Field(description="The product variant it is installed on.")
    quantity_per_system: int = Field(ge=1, description="Units installed per aircraft that carries it (a(h(k),i)).")
    application_share: float = Field(
        gt=0, le=1, description="Share of the product variant's aircraft that carry it (b(h(k),i))."
    )


class AircraftAvailabilityInput(BaseModel):
    """Inputs for Model 8: one aircraft type (O'Malley's MD), its product variants,
    and the items installed on them. All times are in days."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[Item] = Field(min_length=1)
    product_variants: list[ProductVariant] = Field(min_length=1)
    applications: list[Application] = Field(min_length=1)
    cost_cap: float = Field(gt=0, description="Stop the shopping list once its cumulative cost reaches this.")

    @property
    def number_of_systems(self) -> int:
        """Aircraft of every product variant (N(h))."""
        return sum(product_variant.number_of_systems for product_variant in self.product_variants)

    @property
    def systems_by_variant(self) -> dict[str, int]:
        """Each product variant's aircraft, by its name, built at each access."""
        return {
            product_variant.product_variant_name: product_variant.number_of_systems
            for product_variant in self.product_variants
        }

    @model_validator(mode="after")
    def _consistent(self) -> AircraftAvailabilityInput:
        items = [item.item_name for item in self.items]
        product_variants = [product_variant.product_variant_name for product_variant in self.product_variants]
        for label, names in (("item_name", items), ("product_variant_name", product_variants)):
            if len(names) != len(set(names)):
                raise ValueError(f"{label} must be unique")
        pairs = Counter((a.item_name, a.product_variant_name) for a in self.applications)
        if any(count > 1 for count in pairs.values()):
            raise ValueError("an item may be applied to a product variant only once")
        if not {item for item, _ in pairs} <= set(items) or not {
            product_variant for _, product_variant in pairs
        } <= set(product_variants):
            raise ValueError("every application must name an item and a product variant of this input")
        if set(items) - {item for item, _ in pairs}:
            raise ValueError("every item must be applied to at least one product variant")
        if len({product_variant.operating_hours_per_system is None for product_variant in self.product_variants}) > 1:
            raise ValueError("operating_hours_per_system must be given for every product variant or for none")
        if self.product_variants[0].operating_hours_per_system is None and any(
            i.demand_per_operating_hour for i in self.items
        ):
            raise ValueError(
                "an item with demand_per_operating_hour needs operating_hours_per_system on every product variant"
            )
        return self
