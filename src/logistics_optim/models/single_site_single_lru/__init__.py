"""Model 1 (Svanberg, "Optimization of spare part inventories on several
levels"): one site, one line-replaceable unit (LRU).

Source: Section 1 of the paper.
"""

from logistics_optim.registry import ModelSpec
from logistics_optim.tabular import TabularLayout

from .compute import (
    backorder_table,
    backorder_tables,
    basket_for_availability_targets,
    basket_for_target,
    check_computable,
    default_max_stock_level,
    optimal_stock_level,
    postcheck,
    precompute,
    raised_precision_needed,
    table_rows,
    work,
)
from .example import EXAMPLE
from .plots import plot_efficient_curve, plot_metrics_vs_stock
from .raw_schema import SingleSiteSingleLRURawInput, resolve
from .schema import SingleSiteSingleLRUInput

SPEC = ModelSpec(
    name="single_site_single_lru",
    raw_input=SingleSiteSingleLRURawInput,
    final_input=SingleSiteSingleLRUInput,
    resolve=resolve,
    core_table=backorder_table,
    table_rows=table_rows,
    work=work,
    precompute=precompute,
    postcheck=postcheck,
    availability_baskets=basket_for_availability_targets,
    plots={"efficient_curve": plot_efficient_curve, "metrics_vs_stock": plot_metrics_vs_stock},
    example=EXAMPLE,
    tabular=TabularLayout(SingleSiteSingleLRURawInput, scalar_sheet="items"),
)

__all__ = [
    "EXAMPLE",
    "SPEC",
    "SingleSiteSingleLRUInput",
    "SingleSiteSingleLRURawInput",
    "backorder_table",
    "backorder_tables",
    "basket_for_availability_targets",
    "basket_for_target",
    "check_computable",
    "default_max_stock_level",
    "optimal_stock_level",
    "postcheck",
    "precompute",
    "raised_precision_needed",
    "resolve",
    "table_rows",
    "work",
]
