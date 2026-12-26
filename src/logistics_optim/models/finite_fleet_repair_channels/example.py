"""One filled-in input for Model 7: what `examples/finite_fleet_repair_channels.xlsx`
holds. 24 aircraft operate 3 hours a day with one removal per 150 operating hours;
60% of the removed LRUs go to the base workshop (4 days a repair), which
sends 30% of them on to the depot (20 days a repair) with the rest. With a
free channel for every LRU some 6.7 are in repair at any time, over a
quarter of the fleet, so even the lowest availability target (80%) needs
spares. A spare costs 50,000, a base channel 20,000 and a depot channel
25,000."""

from .raw_schema import FiniteFleetRepairChannelsRawInput

EXAMPLE = FiniteFleetRepairChannelsRawInput(
    item_name="hydraulic_pump",
    number_of_systems=24,
    operating_hours_per_system=3.0,
    mtbr_hours=150.0,
    share_to_base_repair=0.6,
    share_base_repair_to_depot=0.3,
    base_mean_repair_time=4.0,
    depot_mean_repair_time=20.0,
    unit_price=50_000.0,
    base_channel_cost=20_000.0,
    depot_channel_cost=25_000.0,
)
