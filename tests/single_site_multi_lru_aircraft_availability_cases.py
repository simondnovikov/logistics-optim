"""What several of Model 8's test files use."""

import pandas as pd
import pytest

from logistics_optim.models.single_site_multi_lru_aircraft_availability import (
    AircraftAvailabilityInput,
    Application,
    Item,
    ProductVariant,
    installed_units,
    use_factors,
)
from logistics_optim.models.single_site_single_lru import SingleSiteSingleLRUInput
from logistics_optim.models.single_site_single_lru.compute import backorder_table


def one_product_variant(items: list[Item], aircraft: int, applications: list[Application] | None = None, **update) -> AircraftAvailabilityInput:
    return AircraftAvailabilityInput(
        items=items,
        product_variants=[ProductVariant(product_variant_name="only", number_of_systems=aircraft)],
        applications=applications
        or [Application(item_name=i.item_name, product_variant_name="only", quantity_per_system=1, application_share=1.0) for i in items],
        cost_cap=update.pop("cost_cap", 1e9),
    )


def ebo(item: Item, level: int) -> float:
    model_1 = SingleSiteSingleLRUInput(
        demand_rate=item.demand_rate,
        repair_turnaround_time=item.repair_turnaround_time,
        unit_price=item.unit_price,
        max_stock_level=level,
    )
    return backorder_table(model_1).loc[level, "expected_backorders"]


def product_formula(params: AircraftAvailabilityInput, stock: dict[str, int]) -> float:
    """Equations (2.2), (2.4) and (2.5) written out, aircraft by product variant."""
    factors = use_factors(params)
    installed = installed_units(params)
    sizes = {s.product_variant_name: s.number_of_systems for s in params.product_variants}
    availability = 1.0
    for item in params.items:
        backorders = ebo(item, stock[item.item_name])
        on = {a.product_variant_name: a for a in params.applications if a.item_name == item.item_name}
        q = 0.0
        for product_variant, size in sizes.items():
            if product_variant not in on:
                q += size
                continue
            a = on[product_variant]
            hole = factors[item.item_name, product_variant] * backorders / installed[item.item_name]
            carrying = a.application_share * size
            q += (size - carrying) + carrying * (1 - hole) ** a.quantity_per_system
        availability *= q / params.number_of_systems
    return availability


def stock_of(row: pd.Series) -> dict[str, int]:
    return {c.removeprefix("stock_level_"): int(v) for c, v in row.items() if c.startswith("stock_level_")}


@pytest.fixture
def params() -> AircraftAvailabilityInput:
    """Two product variants with different operating hours; a pump twice per
    aircraft, a pod on half of one product variant's aircraft (both removed per
    operating hour), a sensor on one product variant four times."""
    return AircraftAvailabilityInput(
        items=[
            Item(
                item_name="pump",
                demand_rate=1.0,
                repair_turnaround_time=6.0,
                unit_price=100.0,
                max_stock_level=20,
                demand_per_operating_hour=True,
            ),
            Item(
                item_name="pod",
                demand_rate=0.4,
                repair_turnaround_time=10.0,
                unit_price=300.0,
                max_stock_level=15,
                demand_per_operating_hour=True,
            ),
            Item(item_name="sensor", demand_rate=2.0, repair_turnaround_time=4.0, unit_price=40.0, max_stock_level=25),
        ],
        product_variants=[
            ProductVariant(product_variant_name="a", number_of_systems=12, operating_hours_per_system=2.0),
            ProductVariant(product_variant_name="b", number_of_systems=8, operating_hours_per_system=1.0),
        ],
        applications=[
            Application(item_name="pump", product_variant_name="a", quantity_per_system=2, application_share=1.0),
            Application(item_name="pump", product_variant_name="b", quantity_per_system=2, application_share=1.0),
            Application(item_name="pod", product_variant_name="a", quantity_per_system=1, application_share=0.5),
            Application(item_name="sensor", product_variant_name="b", quantity_per_system=4, application_share=1.0),
        ],
        cost_cap=5000.0,
    )
