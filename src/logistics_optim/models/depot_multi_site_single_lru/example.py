"""One filled-in input for Model 3: what `examples/depot_multi_site_single_lru.xlsx`
holds. Three sites, two giving fleet and reliability figures, the third its
demand rate directly; ten days of repair at the depot and two days of
transit each way keep enough units in the pipelines that the lowest
availability target (80%) needs stock at the depot and at every site."""

from .raw_schema import DepotMultiSiteSingleLRURawInput, ItemRawInput, SiteRawInput

EXAMPLE = DepotMultiSiteSingleLRURawInput(
    items=[ItemRawInput(item_name="hydraulic_pump", unit_price=8500.0, repair_turnaround_time=10.0)],
    sites=[
        SiteRawInput(site_name="north", number_of_systems=16, operating_hours_per_system=6.0, mtbr_hours=120.0),
        SiteRawInput(site_name="south", number_of_systems=12, operating_hours_per_system=6.0, mtbr_hours=120.0),
        SiteRawInput(site_name="east", demand_rate=3.0, demand_rate_time_unit="week"),
    ],
    transit_time_site_to_depot=2.0,
    transit_time_depot_to_site=48.0,
    transit_time_depot_to_site_unit="hour",
    number_of_systems=36,
)
