"""What several of Model 7's test files use."""

from logistics_optim.models.finite_fleet_repair_channels import (
    FiniteFleetRepairChannelsInput,
)


def small(**update) -> FiniteFleetRepairChannelsInput:
    values = {
        "number_of_systems": 3,
        "demand_rate_per_system": 0.7,
        "share_to_site_repair": 0.6,
        "share_site_repair_to_depot": 0.25,
        "site_mean_repair_time": 0.8,
        "depot_mean_repair_time": 1.9,
        "unit_price": 5.0,
        "site_channel_cost": 2.0,
        "depot_channel_cost": 3.0,
        "max_stock_level": 3,
        "max_site_channels": 4,
        "max_depot_channels": 5,
    }
    return FiniteFleetRepairChannelsInput(**(values | update))
