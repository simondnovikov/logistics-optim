"""One filled-in input for Model 2: what `examples/single_site_multi_lru.xlsx`
holds. Two items give their fleet and reliability figures, the third its
demand rate directly, in other time units; the lowest availability target
(80%) needs stock of every item."""

from ..single_site_single_lru.example import EXAMPLE as _PUMP
from .raw_schema import ItemRawInput, SingleSiteMultiLRURawInput

EXAMPLE = SingleSiteMultiLRURawInput(
    items=[
        ItemRawInput(**_PUMP.model_dump()),
        ItemRawInput(
            number_of_systems=40,
            operating_hours_per_system=6.0,
            mtbr_hours=240.0,
            repair_turnaround_time=5.0,
            unit_price=3000.0,
            item_name="avionics_module",
        ),
        ItemRawInput(
            demand_rate=21.0,
            demand_rate_time_unit="week",
            repair_turnaround_time=48.0,
            repair_turnaround_time_unit="hour",
            unit_price=500.0,
            item_name="sensor_pod",
        ),
    ],
    cost_cap=500_000.0,
    number_of_systems=40,
)
