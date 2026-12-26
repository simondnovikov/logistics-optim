"""Model 2 (Svanberg, "Optimization of spare part inventories on several
levels"): one site, several independent line-replaceable units (LRUs),
allocated via the Marginal Allocation Algorithm.

Source: Section 2 of the paper.
"""

from logistics_optim.registry import ModelSpec
from logistics_optim.tabular import TabularLayout

from .compute import (
    analytic_efficient_solutions,
    basket_for_availability_targets,
    basket_for_target,
    efficient_solutions,
    item_tables,
    optimal_solution,
    postcheck,
    precompute,
    step_availability,
    table_rows,
    work,
)
from .example import EXAMPLE
from .plots import plot_efficient_curve, plot_stock_levels_by_item
from .raw_schema import ItemRawInput, SingleSiteMultiLRURawInput, resolve
from .schema import LRUItem, SingleSiteMultiLRUInput

SPEC = ModelSpec(
    name="single_site_multi_lru",
    raw_input=SingleSiteMultiLRURawInput,
    final_input=SingleSiteMultiLRUInput,
    resolve=resolve,
    core_table=analytic_efficient_solutions,
    table_rows=table_rows,
    work=work,
    precompute=precompute,
    postcheck=postcheck,
    availability_baskets=basket_for_availability_targets,
    plots={"efficient_curve": plot_efficient_curve, "stock_levels_by_item": plot_stock_levels_by_item},
    example=EXAMPLE,
    tabular=TabularLayout(SingleSiteMultiLRURawInput, scalar_sheet="settings"),
)

__all__ = [
    "EXAMPLE",
    "SPEC",
    "ItemRawInput",
    "LRUItem",
    "SingleSiteMultiLRUInput",
    "SingleSiteMultiLRURawInput",
    "analytic_efficient_solutions",
    "basket_for_availability_targets",
    "basket_for_target",
    "efficient_solutions",
    "item_tables",
    "optimal_solution",
    "postcheck",
    "precompute",
    "resolve",
    "step_availability",
    "table_rows",
    "work",
]
