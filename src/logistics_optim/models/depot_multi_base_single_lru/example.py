"""One filled-in input for Model 3: what `examples/depot_multi_base_single_lru.xlsx`
holds. Three bases, two giving fleet and reliability figures, the third its
arrival rate directly; ten days of repair at the depot and two days of
transport each way keep enough units in the pipelines that the lowest
availability target (80%) needs stock at the depot and at every base."""

from .raw_schema import BaseRawInput, DepotMultiBaseSingleLRURawInput, ItemRawInput

EXAMPLE = DepotMultiBaseSingleLRURawInput(
    items=[ItemRawInput(item_name="hydraulic_pump", unit_price=8500.0, mean_repair_time=10.0)],
    bases=[
        BaseRawInput(base_name="north", number_of_systems=16, operating_hours_per_system=6.0, mtbr_hours=120.0),
        BaseRawInput(base_name="south", number_of_systems=12, operating_hours_per_system=6.0, mtbr_hours=120.0),
        BaseRawInput(base_name="east", arrival_rate=3.0, arrival_rate_time_unit="week"),
    ],
    transport_time_base_to_depot=2.0,
    transport_time_depot_to_base=48.0,
    transport_time_depot_to_base_unit="hour",
    number_of_systems=36,
)
