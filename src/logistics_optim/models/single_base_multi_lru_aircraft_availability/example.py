"""One filled-in input for Model 8: what
`examples/single_base_multi_lru_aircraft_availability.xlsx` holds. Two
subtypes flying different hours; four items given their arrival rates in
four ways, installed once, twice, or on half of one subtype's aircraft;
the lowest availability target (80%) needs stock of every item."""

from .raw_schema import (
    AircraftAvailabilityRawInput,
    ApplicationRawInput,
    ItemRawInput,
    SubtypeRawInput,
)

EXAMPLE = AircraftAvailabilityRawInput(
    items=[
        ItemRawInput(item_name="radar", mtbr_hours=150.0, mean_repair_time=20.0, unit_cost=120_000.0),
        ItemRawInput(
            item_name="hydraulic_pump", removals_per_1000_hours=10.0, mean_repair_time=10.0, unit_cost=8_500.0
        ),
        ItemRawInput(
            item_name="seat_sequencer",
            arrival_rate=0.7,
            arrival_rate_time_unit="week",
            mean_repair_time=30.0,
            unit_cost=15_000.0,
        ),
        ItemRawInput(
            item_name="ecm_pod",
            mtbr_calendar_time=2.0,
            mtbr_calendar_time_unit="month",
            mean_repair_time=360.0,
            mean_repair_time_unit="hour",
            unit_cost=40_000.0,
        ),
    ],
    subtypes=[
        SubtypeRawInput(subtype_name="single_seat", number_of_systems=30, utilization_per_system=1.5),
        SubtypeRawInput(subtype_name="two_seat", number_of_systems=10, utilization_per_system=1.0),
    ],
    applications=[
        ApplicationRawInput(item_name="hydraulic_pump", subtype_name="single_seat", qpa=2),
        ApplicationRawInput(item_name="hydraulic_pump", subtype_name="two_seat", qpa=2),
        ApplicationRawInput(item_name="seat_sequencer", subtype_name="single_seat", qpa=1),
        ApplicationRawInput(item_name="seat_sequencer", subtype_name="two_seat", qpa=2),
        ApplicationRawInput(item_name="ecm_pod", subtype_name="single_seat", application_share=0.5),
    ],
    cost_cap=3_000_000.0,
)
