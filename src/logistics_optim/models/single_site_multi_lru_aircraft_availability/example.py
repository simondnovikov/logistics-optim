"""One filled-in input for Model 8: what
`examples/single_site_multi_lru_aircraft_availability.xlsx` holds. A civil
fleet of two product variants with different operating hours; four items given
their demand rates in four ways, installed once, twice, or on half of one
product variant's aircraft; the lowest availability target (80%) needs stock of
every item."""

from .raw_schema import (
    AircraftAvailabilityRawInput,
    ApplicationRawInput,
    ItemRawInput,
    ProductVariantRawInput,
)

EXAMPLE = AircraftAvailabilityRawInput(
    items=[
        ItemRawInput(item_name="radar", mtbr_hours=150.0, repair_turnaround_time=20.0, unit_price=120_000.0),
        ItemRawInput(
            item_name="hydraulic_pump", removals_per_1000_hours=10.0, repair_turnaround_time=10.0, unit_price=8_500.0
        ),
        ItemRawInput(
            item_name="cargo_door_actuator",
            demand_rate=0.7,
            demand_rate_time_unit="week",
            repair_turnaround_time=30.0,
            unit_price=15_000.0,
        ),
        ItemRawInput(
            item_name="satcom_terminal",
            mtbr_calendar_time=2.0,
            mtbr_calendar_time_unit="month",
            repair_turnaround_time=360.0,
            repair_turnaround_time_unit="hour",
            unit_price=40_000.0,
        ),
    ],
    product_variants=[
        ProductVariantRawInput(
            product_variant_name="passenger", number_of_systems=30, operating_hours_per_system=1.5
        ),
        ProductVariantRawInput(product_variant_name="freighter", number_of_systems=10, operating_hours_per_system=1.0),
    ],
    applications=[
        ApplicationRawInput(item_name="hydraulic_pump", product_variant_name="passenger", quantity_per_system=2),
        ApplicationRawInput(item_name="hydraulic_pump", product_variant_name="freighter", quantity_per_system=2),
        ApplicationRawInput(item_name="cargo_door_actuator", product_variant_name="passenger", quantity_per_system=1),
        ApplicationRawInput(item_name="cargo_door_actuator", product_variant_name="freighter", quantity_per_system=2),
        ApplicationRawInput(item_name="satcom_terminal", product_variant_name="passenger", application_share=0.5),
    ],
    cost_cap=3_000_000.0,
)
