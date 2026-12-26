"""Model 9 (Slay et al., *Optimizing Spares Support: The Aircraft
Sustainability Model*, 1996): a depot and one site, several LRUs, demand
driven by an operating program that changes from day to day; expected
backorders and availability with cannibalization at the end of one day.

Source: Chapter 3 (Sections 3.2-3.4) and Appendix B for the pipelines on
a given day, Section 2.2.3 for the depot/site split, Chapter 4 (Sections
4.1 and 4.2.2) for availability and the shopping list.
"""

from logistics_optim.registry import ModelSpec
from logistics_optim.tabular import TabularLayout

from .compute import (
    ProgramHours,
    analytic_shopping_list,
    basket_for_availability_targets,
    check_computable,
    depot_table,
    expected_systems_down,
    item_pipeline_means,
    item_table,
    item_tables,
    largest_pipeline_mean,
    log_confidence_columns,
    operating_hours,
    pipeline_means,
    postcheck,
    precompute,
    raised_precision_needed,
    shopping_list,
    site_table,
    table_rows,
    work,
)
from .example import EXAMPLE
from .plots import (
    plot_availability_curve,
    plot_efficient_curve,
    plot_stock_levels_by_item,
)
from .raw_schema import (
    DepotSingleSiteMultiLRUOperatingProgramRawInput,
    ItemRawInput,
    OperatingPeriodRawInput,
    resolve,
)
from .schema import (
    DepotSingleSiteMultiLRUOperatingProgramInput,
    LRUItem,
    OperatingPeriod,
)

SPEC = ModelSpec(
    name="depot_single_site_multi_lru_operating_program",
    raw_input=DepotSingleSiteMultiLRUOperatingProgramRawInput,
    final_input=DepotSingleSiteMultiLRUOperatingProgramInput,
    resolve=resolve,
    core_table=analytic_shopping_list,
    table_rows=table_rows,
    work=work,
    precompute=precompute,
    postcheck=postcheck,
    availability_baskets=basket_for_availability_targets,
    plots={
        "availability_curve": plot_availability_curve,
        "efficient_curve": plot_efficient_curve,
        "stock_levels_by_item": plot_stock_levels_by_item,
    },
    example=EXAMPLE,
    tabular=TabularLayout(DepotSingleSiteMultiLRUOperatingProgramRawInput, scalar_sheet="settings"),
)

__all__ = [
    "EXAMPLE",
    "SPEC",
    "DepotSingleSiteMultiLRUOperatingProgramInput",
    "DepotSingleSiteMultiLRUOperatingProgramRawInput",
    "ItemRawInput",
    "LRUItem",
    "OperatingPeriod",
    "OperatingPeriodRawInput",
    "ProgramHours",
    "analytic_shopping_list",
    "basket_for_availability_targets",
    "check_computable",
    "depot_table",
    "expected_systems_down",
    "item_pipeline_means",
    "item_table",
    "item_tables",
    "largest_pipeline_mean",
    "log_confidence_columns",
    "operating_hours",
    "pipeline_means",
    "postcheck",
    "precompute",
    "raised_precision_needed",
    "resolve",
    "shopping_list",
    "site_table",
    "table_rows",
    "work",
]
