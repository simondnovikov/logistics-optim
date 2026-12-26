"""One filled-in input for Model 5: what
`examples/depot_multi_site_single_lru_multi_sru.xlsx` holds. Model 3's three
sites, two giving fleet and reliability figures, the third its demand rate
directly, and an engine whose three SRUs are given as in Model 4: two by
their share of the engine's removals, the third by its own demand rate in
another time unit. A spare engine costs 61,000 at a site, 60,000 at the
depot (`depot_unit_price`) and 58,000 at the south site, which gives its
own price; the other two sites leave theirs blank. The SRUs' repair times
are long against the engine's, and three days of transit from the depot
keep enough engines in the sites' pipelines, so the lowest availability
target (80%) needs spare engines at the depot and at every site, and
spares of every SRU."""

from .raw_schema import (
    DepotMultiSiteSingleLRUMultiSRURawInput,
    ItemRawInput,
    SiteRawInput,
    SRURawInput,
)

EXAMPLE = DepotMultiSiteSingleLRUMultiSRURawInput(
    items=[ItemRawInput(item_name="engine", unit_price=61000.0, repair_turnaround_time_sru_in_stock=5.0)],
    sites=[
        SiteRawInput(site_name="north", number_of_systems=16, operating_hours_per_system=6.0, mtbr_hours=120.0),
        SiteRawInput(
            site_name="south",
            number_of_systems=12,
            operating_hours_per_system=6.0,
            mtbr_hours=120.0,
            unit_price=58000.0,
        ),
        SiteRawInput(site_name="east", demand_rate=3.0, demand_rate_time_unit="week"),
    ],
    srus=[
        SRURawInput(sru_name="compressor", unit_price=12000.0, repair_turnaround_time=20.0, share_of_lru_removals=0.5),
        SRURawInput(
            sru_name="turbine",
            unit_price=15000.0,
            repair_turnaround_time=600.0,
            repair_turnaround_time_unit="hour",
            share_of_lru_removals=0.3,
        ),
        SRURawInput(
            sru_name="fuel_control",
            unit_price=4000.0,
            repair_turnaround_time=15.0,
            demand_rate=2.5,
            demand_rate_time_unit="week",
        ),
    ],
    transit_time_site_to_depot=2.0,
    transit_time_depot_to_site=72.0,
    transit_time_depot_to_site_unit="hour",
    depot_unit_price=60000.0,
    cost_cap=2_000_000.0,
    number_of_systems=36,
)
