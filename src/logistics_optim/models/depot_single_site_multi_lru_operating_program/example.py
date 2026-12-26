"""One filled-in input for Model 9: what
`examples/depot_single_site_multi_lru_operating_program.xlsx` holds. A fleet of
24 operates 48 hours a day in routine operation, 192 at a peak from day 1 and
120 from day 8; the evaluation day is day 10. Four items, two of them installed
twice on each system, give their removals per operating hour in both ways and
their times in days, hours and weeks; on day 10 every item's pipeline holds
enough units that the lowest availability target (80%) needs spares of every
item."""

from .raw_schema import (
    DepotSingleSiteMultiLRUOperatingProgramRawInput,
    ItemRawInput,
    OperatingPeriodRawInput,
)

EXAMPLE = DepotSingleSiteMultiLRUOperatingProgramRawInput(
    items=[
        ItemRawInput(
            item_name="radar",
            unit_price=120_000.0,
            mtbr_hours=150.0,
            depot_repair_share=0.6,
            site_repair_turnaround_time=4.0,
            order_and_shipping_time=5.0,
            depot_repair_and_transit_time=30.0,
        ),
        ItemRawInput(
            item_name="flight_control_computer",
            unit_price=45_000.0,
            removals_per_1000_hours=4.0,
            quantity_per_system=2,
            depot_repair_share=0.3,
            site_repair_turnaround_time=3.0,
            order_and_shipping_time=4.0,
            depot_repair_and_transit_time=20.0,
        ),
        ItemRawInput(
            item_name="hydraulic_pump",
            unit_price=8_000.0,
            mtbr_hours=300.0,
            quantity_per_system=2,
            depot_repair_share=0.2,
            site_repair_turnaround_time=48.0,
            site_repair_turnaround_time_unit="hour",
            order_and_shipping_time=1.0,
            order_and_shipping_time_unit="week",
            depot_repair_and_transit_time=25.0,
        ),
        ItemRawInput(
            item_name="navigation_unit",
            unit_price=20_000.0,
            removals_per_1000_hours=5.0,
            depot_repair_share=0.5,
            site_repair_turnaround_time=5.0,
            order_and_shipping_time=3.0,
            depot_repair_and_transit_time=15.0,
        ),
    ],
    operating_program=[
        OperatingPeriodRawInput(from_day=0, operating_hours_per_day=48.0),
        OperatingPeriodRawInput(from_day=1, operating_hours_per_day=192.0),
        OperatingPeriodRawInput(from_day=8, operating_hours_per_day=120.0),
    ],
    evaluation_day=10,
    number_of_systems=24,
)
