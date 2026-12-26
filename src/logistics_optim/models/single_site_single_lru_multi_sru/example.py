"""One filled-in input for Model 4: what
`examples/single_site_single_lru_multi_sru.xlsx` holds. An engine on a civil
fleet of 24 aircraft, its demand rate from fleet and reliability figures; two
of its three SRUs give their share of the engine's removals, the third its own
demand rate in another time unit. The SRUs' repair times are long against the
engine's, so the lowest availability target (80%) needs spare engines and
spares of every SRU."""

from .raw_schema import ItemRawInput, SingleSiteSingleLRUMultiSRURawInput, SRURawInput

EXAMPLE = SingleSiteSingleLRUMultiSRURawInput(
    items=[
        ItemRawInput(
            item_name="engine",
            unit_price=60000.0,
            repair_turnaround_time_sru_in_stock=5.0,
            number_of_systems=24,
            operating_hours_per_system=4.0,
            mtbr_hours=100.0,
        )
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
            demand_rate=1.344,
            demand_rate_time_unit="week",
        ),
    ],
    cost_cap=1_000_000.0,
    number_of_systems=24,
)
