"""One filled-in input for Model 6: what `examples/depot_multi_base_single_lru_lateral.xlsx`
holds. Three bases, two giving fleet and reliability figures, the third its
arrival rate directly, with every input inside the range the source fitted
its interpolation on: an eight-day order and ship time, thirty days from a
removal to the end of its repair at the depot, about 0.22 removals a day
per base and two days between bases. The pipelines hold about 25 units
against 24 systems, so the lowest availability target (80%) needs stock at
the depot and at every base."""

from ..depot_multi_base_single_lru.raw_schema import BaseRawInput, ItemRawInput
from .raw_schema import DepotMultiBaseSingleLRULateralRawInput

EXAMPLE = DepotMultiBaseSingleLRULateralRawInput(
    items=[ItemRawInput(item_name="hydraulic_pump", unit_price=8500.0, mean_repair_time=28.0)],
    bases=[
        BaseRawInput(base_name="north", number_of_systems=10, operating_hours_per_system=3.0, mtbr_hours=100.0),
        BaseRawInput(base_name="south", number_of_systems=8, operating_hours_per_system=3.0, mtbr_hours=120.0),
        BaseRawInput(base_name="east", arrival_rate=1.05, arrival_rate_time_unit="week"),
    ],
    transport_time_base_to_depot=2.0,
    transport_time_depot_to_base=192.0,
    transport_time_depot_to_base_unit="hour",
    lateral_supply_time=2.0,
    number_of_systems=24,
)
