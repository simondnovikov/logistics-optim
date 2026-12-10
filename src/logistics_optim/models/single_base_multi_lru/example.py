"""One filled-in input for Model 2: what `examples/single_base_multi_lru.xlsx`
holds. Two items give their fleet and reliability figures, the third its
arrival rate directly, in other time units; the lowest availability target
(80%) needs stock of every item."""

from ..single_base_single_lru.example import EXAMPLE as _PUMP
from ..single_base_single_lru.raw_schema import SingleBaseSingleLRURawInput
from .raw_schema import SingleBaseMultiLRURawInput

EXAMPLE = SingleBaseMultiLRURawInput(
    items=[
        _PUMP,
        SingleBaseSingleLRURawInput(
            number_of_systems=40,
            utilization_per_system=6.0,
            mtbr_hours=240.0,
            mean_repair_time=5.0,
            unit_cost=3000.0,
            item_name="avionics_module",
        ),
        SingleBaseSingleLRURawInput(
            arrival_rate=21.0,
            arrival_rate_time_unit="week",
            mean_repair_time=48.0,
            mean_repair_time_unit="hour",
            unit_cost=500.0,
            item_name="sensor_pod",
        ),
    ],
    cost_cap=500_000.0,
    number_of_systems=40,
)
