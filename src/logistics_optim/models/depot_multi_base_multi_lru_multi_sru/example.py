"""One filled-in input for Model 11: what
`examples/depot_multi_base_multi_lru_multi_sru.xlsx` holds."""

from .raw_schema import (
    ArrivalRawInput,
    BaseRawInput,
    DepotMultiBaseMultiLRUMultiSRURawInput,
    ItemRawInput,
    SRURawInput,
)

EXAMPLE = DepotMultiBaseMultiLRUMultiSRURawInput(
    items=[
        ItemRawInput(item_name="engine", unit_price=60000.0, mean_repair_time=5.0, mtbr_hours=120.0),
        ItemRawInput(item_name="radar", unit_price=20000.0, mean_repair_time=2.0, max_item_cost=500000.0),
    ],
    bases=[
        BaseRawInput(base_name="north", number_of_systems=16, operating_hours_per_system=6.0),
        BaseRawInput(base_name="south", number_of_systems=12, operating_hours_per_system=6.0),
        BaseRawInput(
            base_name="east", number_of_systems=8, operating_hours_per_system=42.0, operating_hours_time_unit="week"
        ),
    ],
    arrivals=[
        ArrivalRawInput(item_name="radar", base_name="north", arrival_rate=0.5),
        ArrivalRawInput(item_name="radar", base_name="south", arrival_rate=3.0, arrival_rate_time_unit="week"),
        ArrivalRawInput(item_name="radar", base_name="east", arrival_rate=0.25),
    ],
    srus=[
        SRURawInput(
            item_name="engine",
            sru_name="compressor",
            unit_price=12000.0,
            mean_repair_time=8.0,
            share_of_lru_failures=0.5,
        ),
        SRURawInput(
            item_name="engine",
            sru_name="turbine",
            unit_price=15000.0,
            mean_repair_time=240.0,
            mean_repair_time_unit="hour",
            share_of_lru_failures=0.3,
        ),
        SRURawInput(
            item_name="engine",
            sru_name="fuel_control",
            unit_price=4000.0,
            mean_repair_time=6.0,
            arrival_rate=2.5,
            arrival_rate_time_unit="week",
        ),
        SRURawInput(
            item_name="radar",
            sru_name="transmitter",
            unit_price=6000.0,
            mean_repair_time=10.0,
            share_of_lru_failures=0.6,
        ),
        SRURawInput(
            item_name="radar", sru_name="receiver", unit_price=5000.0, mean_repair_time=8.0, share_of_lru_failures=0.4
        ),
    ],
    transport_time_base_to_depot=2.0,
    transport_time_depot_to_base=72.0,
    transport_time_depot_to_base_unit="hour",
    cost_cap=2_000_000.0,
)
