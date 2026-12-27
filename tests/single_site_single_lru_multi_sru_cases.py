"""What several of Model 4's test files use."""

from logistics_optim.models.single_site_single_lru_multi_sru import (
    SRU,
    SingleSiteSingleLRUMultiSRUInput,
)


def small(
    approximation: str = "vari-metric",
    *,
    lru_cost: float = 3.0,
    b_cost: float = 2.0,
    cost_cap: float = 12.0,
    lru_time: float = 1.0,
) -> SingleSiteSingleLRUMultiSRUInput:
    return SingleSiteSingleLRUMultiSRUInput(
        unit_price=lru_cost,
        repair_turnaround_time_sru_in_stock=lru_time,
        srus=[
            SRU(sru_name="a", demand_rate=0.5, repair_turnaround_time=2.0, unit_price=1.0),
            SRU(sru_name="b", demand_rate=0.3, repair_turnaround_time=4.0, unit_price=b_cost),
        ],
        cost_cap=cost_cap,
        approximation=approximation,
    )
