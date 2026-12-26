"""One filled-in input for Model 10: what
`examples/depot_multi_base_multi_lru.xlsx` holds. Three LRUs at a depot and
three bases: two give reliability figures, applied to each base's fleet, the
third its arrival rate at every base on the `arrivals` sheet. The lowest
availability target (80%) needs stock of every LRU at the depot and at every
base."""

from .raw_schema import (
    ArrivalRawInput,
    BaseRawInput,
    DepotMultiBaseMultiLRURawInput,
    ItemRawInput,
)

EXAMPLE = DepotMultiBaseMultiLRURawInput(
    items=[
        ItemRawInput(item_name="hydraulic_pump", unit_price=8500.0, mean_repair_time=10.0, mtbr_hours=120.0),
        ItemRawInput(item_name="avionics_module", unit_price=3000.0, mean_repair_time=5.0, removals_per_1000_hours=5.0),
        ItemRawInput(item_name="sensor_pod", unit_price=5000.0, mean_repair_time=1.0, mean_repair_time_unit="week"),
    ],
    bases=[
        BaseRawInput(base_name="north", number_of_systems=16, operating_hours_per_system=6.0),
        BaseRawInput(base_name="south", number_of_systems=12, operating_hours_per_system=6.0),
        BaseRawInput(
            base_name="east", number_of_systems=8, operating_hours_per_system=42.0, operating_hours_time_unit="week"
        ),
    ],
    arrivals=[
        ArrivalRawInput(item_name="sensor_pod", base_name="north", arrival_rate=0.5),
        ArrivalRawInput(item_name="sensor_pod", base_name="south", arrival_rate=3.0, arrival_rate_time_unit="week"),
        ArrivalRawInput(item_name="sensor_pod", base_name="east", arrival_rate=0.25),
    ],
    transport_time_base_to_depot=2.0,
    transport_time_depot_to_base=48.0,
    transport_time_depot_to_base_unit="hour",
)
