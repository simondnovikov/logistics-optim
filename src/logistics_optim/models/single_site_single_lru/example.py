"""One filled-in input for Model 1: what `examples/single_site_single_lru.xlsx`
holds. 40 systems operating 6 hours a day, one removal per 120 operating hours and
10 days of repair put 20 units in the repair pipeline, so even the lowest
availability target (80%) needs stock."""

from .raw_schema import SingleSiteSingleLRURawInput

EXAMPLE = SingleSiteSingleLRURawInput(
    number_of_systems=40,
    operating_hours_per_system=6.0,
    mtbr_hours=120.0,
    repair_turnaround_time=10.0,
    unit_price=8500.0,
    item_name="hydraulic_pump",
)
