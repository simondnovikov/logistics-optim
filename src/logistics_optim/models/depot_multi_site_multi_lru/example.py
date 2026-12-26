"""One filled-in input for Model 10: what
`examples/depot_multi_site_multi_lru.xlsx` holds. Three LRUs at a depot and
three sites: two give reliability figures, applied to each site's fleet, the
third its demand rate at every site on the `demand_rates` sheet. The lowest
availability target (80%) needs stock of every LRU at the depot and at every
site."""

from .raw_schema import (
    DemandRateRawInput,
    DepotMultiSiteMultiLRURawInput,
    ItemRawInput,
    SiteRawInput,
)

EXAMPLE = DepotMultiSiteMultiLRURawInput(
    items=[
        ItemRawInput(item_name="hydraulic_pump", unit_price=8500.0, repair_turnaround_time=10.0, mtbr_hours=120.0),
        ItemRawInput(item_name="avionics_module", unit_price=3000.0, repair_turnaround_time=5.0, removals_per_1000_hours=5.0),
        ItemRawInput(item_name="sensor_pod", unit_price=5000.0, repair_turnaround_time=1.0, repair_turnaround_time_unit="week"),
    ],
    sites=[
        SiteRawInput(site_name="north", number_of_systems=16, operating_hours_per_system=6.0),
        SiteRawInput(site_name="south", number_of_systems=12, operating_hours_per_system=6.0),
        SiteRawInput(
            site_name="east", number_of_systems=8, operating_hours_per_system=42.0, operating_hours_time_unit="week"
        ),
    ],
    demand_rates=[
        DemandRateRawInput(item_name="sensor_pod", site_name="north", demand_rate=0.5),
        DemandRateRawInput(item_name="sensor_pod", site_name="south", demand_rate=3.0, demand_rate_time_unit="week"),
        DemandRateRawInput(item_name="sensor_pod", site_name="east", demand_rate=0.25),
    ],
    transit_time_site_to_depot=2.0,
    transit_time_depot_to_site=48.0,
    transit_time_depot_to_site_unit="hour",
)
