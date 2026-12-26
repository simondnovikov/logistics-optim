"""Model 10 (Svanberg, "Optimization of spare part inventories on several
levels"): a central depot with the workshop and several bases, several
independent line-replaceable units (LRUs) sharing one budget.

Source: Section 3.6 of the paper, over Sections 3.1-3.5.
"""

from logistics_optim.registry import ModelSpec
from logistics_optim.tabular import TabularLayout

from .compute import (
    analytic_total_efficient_curve,
    as_model_3,
    basket_for_availability_targets,
    basket_for_target,
    check_computable,
    item_curves,
    most_spares,
    pipeline_means,
    postcheck,
    precompute,
    table_rows,
    total_efficient_curve,
    work,
)
from .example import EXAMPLE
from .plots import plot_efficient_curve, plot_stock_levels_by_item_and_location
from .raw_schema import (
    BaseRawInput,
    BaseStockRawInput,
    DemandRateRawInput,
    DepotMultiBaseMultiLRURawInput,
    ItemRawInput,
    resolve,
)
from .schema import BaseStock, DepotMultiBaseMultiLRUInput, LRUItem

SPEC = ModelSpec(
    name="depot_multi_base_multi_lru",
    raw_input=DepotMultiBaseMultiLRURawInput,
    final_input=DepotMultiBaseMultiLRUInput,
    resolve=resolve,
    core_table=analytic_total_efficient_curve,
    table_rows=table_rows,
    work=work,
    precompute=precompute,
    postcheck=postcheck,
    availability_baskets=basket_for_availability_targets,
    plots={
        "efficient_curve": plot_efficient_curve,
        "stock_levels_by_item_and_location": plot_stock_levels_by_item_and_location,
    },
    example=EXAMPLE,
    tabular=TabularLayout(DepotMultiBaseMultiLRURawInput, scalar_sheet="settings"),
)

__all__ = [
    "EXAMPLE",
    "SPEC",
    "BaseRawInput",
    "BaseStock",
    "BaseStockRawInput",
    "DemandRateRawInput",
    "DepotMultiBaseMultiLRUInput",
    "DepotMultiBaseMultiLRURawInput",
    "ItemRawInput",
    "LRUItem",
    "analytic_total_efficient_curve",
    "as_model_3",
    "basket_for_availability_targets",
    "basket_for_target",
    "check_computable",
    "item_curves",
    "most_spares",
    "pipeline_means",
    "postcheck",
    "precompute",
    "resolve",
    "table_rows",
    "total_efficient_curve",
    "work",
]
