"""One filled-in input for Model 6: what `examples/depot_multi_site_single_lru_lateral.xlsx`
holds. Three sites, two giving fleet and reliability figures, the third its
demand rate directly, with every input inside the range the source fitted
its interpolation on: an eight-day order and shipping time, thirty days from a
removal to the end of its repair at the depot, about 0.22 removals a day
per site and two days between sites. The pipelines hold about 25 units
against 24 systems, so the lowest availability target (80%) needs stock at
the depot and at every site."""

from ..depot_multi_site_single_lru.raw_schema import ItemRawInput, SiteRawInput
from .raw_schema import DepotMultiSiteSingleLRULateralRawInput

EXAMPLE = DepotMultiSiteSingleLRULateralRawInput(
    items=[ItemRawInput(item_name="hydraulic_pump", unit_price=8500.0, repair_turnaround_time=28.0)],
    sites=[
        SiteRawInput(site_name="north", number_of_systems=10, operating_hours_per_system=3.0, mtbr_hours=100.0),
        SiteRawInput(site_name="south", number_of_systems=8, operating_hours_per_system=3.0, mtbr_hours=120.0),
        SiteRawInput(site_name="east", demand_rate=1.05, demand_rate_time_unit="week"),
    ],
    transit_time_site_to_depot=2.0,
    transit_time_depot_to_site=192.0,
    transit_time_depot_to_site_unit="hour",
    lateral_transit_time=2.0,
    number_of_systems=24,
)
