"""Model 11 (Svanberg, "Optimization of spare part inventories on several
levels"): a central depot with the workshop and several sites, several
line-replaceable units (LRUs), each repaired by replacing one of its own
shop-replaceable units (SRUs), all sharing one budget.

Source: Section 5.1 of the paper, over Section 5.
"""

from logistics_optim.registry import ModelSpec
from logistics_optim.tabular import TabularLayout

from .compute import (
    analytic_total_efficient_curve,
    as_model_5,
    basket_for_availability_targets,
    basket_for_target,
    check_computable,
    efficient_rows,
    family_cost_cap,
    family_curves,
    pipeline_means,
    postcheck,
    precompute,
    table_rows,
    total_efficient_curve,
    work,
)
from .example import EXAMPLE
from .plots import plot_efficient_curve, plot_stock_levels_by_family
from .raw_schema import (
    DemandRateRawInput,
    DepotMultiSiteMultiLRUMultiSRURawInput,
    ItemRawInput,
    SiteRawInput,
    SiteStockRawInput,
    SRURawInput,
    resolve,
)
from .schema import (
    DepotMultiSiteMultiLRUMultiSRUInput,
    LRUItem,
    SiteStock,
    SRUStock,
)

SPEC = ModelSpec(
    name="depot_multi_site_multi_lru_multi_sru",
    raw_input=DepotMultiSiteMultiLRUMultiSRURawInput,
    final_input=DepotMultiSiteMultiLRUMultiSRUInput,
    resolve=resolve,
    core_table=analytic_total_efficient_curve,
    table_rows=table_rows,
    work=work,
    precompute=precompute,
    postcheck=postcheck,
    availability_baskets=basket_for_availability_targets,
    plots={
        "efficient_curve": plot_efficient_curve,
        "stock_levels_by_family": plot_stock_levels_by_family,
    },
    example=EXAMPLE,
    tabular=TabularLayout(DepotMultiSiteMultiLRUMultiSRURawInput, scalar_sheet="settings"),
)

__all__ = [
    "EXAMPLE",
    "SPEC",
    "DemandRateRawInput",
    "DepotMultiSiteMultiLRUMultiSRUInput",
    "DepotMultiSiteMultiLRUMultiSRURawInput",
    "ItemRawInput",
    "LRUItem",
    "SRURawInput",
    "SRUStock",
    "SiteRawInput",
    "SiteStock",
    "SiteStockRawInput",
    "analytic_total_efficient_curve",
    "as_model_5",
    "basket_for_availability_targets",
    "basket_for_target",
    "check_computable",
    "efficient_rows",
    "family_cost_cap",
    "family_curves",
    "pipeline_means",
    "postcheck",
    "precompute",
    "resolve",
    "table_rows",
    "total_efficient_curve",
    "work",
]
