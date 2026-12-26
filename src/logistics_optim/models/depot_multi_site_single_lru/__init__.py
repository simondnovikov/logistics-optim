"""Model 3 (Svanberg, "Optimization of spare part inventories on several
levels"): a central depot with the workshop and several sites, one
line-replaceable unit (LRU), under the METRIC or VARI-METRIC approximation.

Source: Section 3 of the paper, Sections 3.1-3.5.
"""

from logistics_optim.registry import ModelSpec
from logistics_optim.tabular import TabularLayout

from .compute import (
    analytic_efficient_curve,
    basket_for_availability_targets,
    basket_for_target,
    check_computable,
    depot_table,
    efficient_curve,
    empty_pipeline_table,
    fixed_depot_solutions,
    max_total_stock,
    negative_binomial_table,
    pipeline_distribution,
    pipeline_means,
    pipeline_moments,
    postcheck,
    precompute,
    raised_precision_needed,
    restricted_curves,
    site_pipelines,
    site_tables,
    southwest_boundary,
    systems_down,
    table_rows,
    work,
)
from .example import EXAMPLE
from .plots import plot_efficient_curve, plot_stock_levels_by_location
from .raw_schema import (
    DepotMultiSiteSingleLRURawInput,
    ItemRawInput,
    SiteRawInput,
    resolve,
)
from .schema import DepotMultiSiteSingleLRUInput, Site

SPEC = ModelSpec(
    name="depot_multi_site_single_lru",
    raw_input=DepotMultiSiteSingleLRURawInput,
    final_input=DepotMultiSiteSingleLRUInput,
    resolve=resolve,
    core_table=analytic_efficient_curve,
    table_rows=table_rows,
    work=work,
    precompute=precompute,
    postcheck=postcheck,
    availability_baskets=basket_for_availability_targets,
    plots={"efficient_curve": plot_efficient_curve, "stock_levels_by_location": plot_stock_levels_by_location},
    example=EXAMPLE,
    tabular=TabularLayout(DepotMultiSiteSingleLRURawInput, scalar_sheet="settings"),
)

__all__ = [
    "EXAMPLE",
    "SPEC",
    "DepotMultiSiteSingleLRUInput",
    "DepotMultiSiteSingleLRURawInput",
    "ItemRawInput",
    "Site",
    "SiteRawInput",
    "analytic_efficient_curve",
    "basket_for_availability_targets",
    "basket_for_target",
    "check_computable",
    "depot_table",
    "efficient_curve",
    "empty_pipeline_table",
    "fixed_depot_solutions",
    "max_total_stock",
    "negative_binomial_table",
    "pipeline_distribution",
    "pipeline_means",
    "pipeline_moments",
    "postcheck",
    "precompute",
    "raised_precision_needed",
    "resolve",
    "restricted_curves",
    "site_pipelines",
    "site_tables",
    "southwest_boundary",
    "systems_down",
    "table_rows",
    "work",
]
