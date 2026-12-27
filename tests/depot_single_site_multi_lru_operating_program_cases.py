"""What several of Model 9's test files use."""

from logistics_optim.models.depot_single_site_multi_lru_operating_program import (
    DepotSingleSiteMultiLRUOperatingProgramInput,
    LRUItem,
    OperatingPeriod,
    ProgramHours,
    pipeline_means,
)

ONE_PROGRAM = [
    OperatingPeriod(from_day=0, operating_hours_per_day=80.0),
    OperatingPeriod(from_day=1, operating_hours_per_day=500.0),
    OperatingPeriod(from_day=5, operating_hours_per_day=300.0),
]
ONE_ITEM = LRUItem(
    item_name="lru",
    unit_price=1.0,
    removals_per_operating_hour=0.012,
    depot_repair_share=0.4,
    site_repair_turnaround_time=4,
    order_and_shipping_time=2,
    depot_repair_and_transit_time=8,
    max_stock_level=40,
)


def one(approximation: str = "vari-metric") -> DepotSingleSiteMultiLRUOperatingProgramInput:
    return DepotSingleSiteMultiLRUOperatingProgramInput(
        items=[ONE_ITEM],
        operating_program=ONE_PROGRAM,
        evaluation_day=5,
        number_of_systems=10,
        cost_cap=40.0,
        approximation=approximation,
    )


def means_of(item: LRUItem, params: DepotSingleSiteMultiLRUOperatingProgramInput, day: int | None = None) -> dict:
    day = params.evaluation_day if day is None else day
    return pipeline_means(item, ProgramHours(params.operating_program), day)


def small(approximation: str = "vari-metric", number_of_systems: int = 3) -> DepotSingleSiteMultiLRUOperatingProgramInput:
    return DepotSingleSiteMultiLRUOperatingProgramInput(
        items=[
            LRUItem(
                item_name="a",
                unit_price=2.0,
                removals_per_operating_hour=0.02,
                depot_repair_share=0.6,
                site_repair_turnaround_time=2,
                order_and_shipping_time=2,
                depot_repair_and_transit_time=6,
                max_stock_level=9,
            ),
            LRUItem(
                item_name="b",
                unit_price=1.0,
                removals_per_operating_hour=0.01,
                quantity_per_system=2,
                depot_repair_share=0.3,
                site_repair_turnaround_time=3,
                order_and_shipping_time=1,
                depot_repair_and_transit_time=4,
                max_stock_level=8,
            ),
        ],
        operating_program=[
            OperatingPeriod(from_day=0, operating_hours_per_day=20.0),
            OperatingPeriod(from_day=2, operating_hours_per_day=90.0),
            OperatingPeriod(from_day=5, operating_hours_per_day=50.0),
        ],
        evaluation_day=6,
        number_of_systems=number_of_systems,
        cost_cap=100.0,
        approximation=approximation,
    )
