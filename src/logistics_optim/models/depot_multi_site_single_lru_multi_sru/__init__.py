"""Model 5 (Svanberg, "Optimization of spare part inventories on several
levels"): a central depot with the workshop and several sites, one
line-replaceable unit (LRU) repaired by replacing one of several
shop-replaceable units (SRUs), under the METRIC approximation.

Source: Section 5 of the paper; Section 5.1, several LRU types each with its
SRUs, is Model 11.
"""

from logistics_optim.registry import ModelSpec
from logistics_optim.tabular import TabularLayout

from .compute import (
    analytic_efficient_curve,
    basket_for_availability_targets,
    basket_for_target,
    check_computable,
    cost_cap_allowance,
    depot_curves,
    depot_lru_table,
    depot_solutions,
    depot_time,
    efficient_curve,
    lru_cost,
    lru_demand_rate,
    pipeline_means,
    postcheck,
    precompute,
    raised_precision_needed,
    restricted_curves,
    site_curve,
    site_distribution,
    site_spares_within,
    site_tables,
    sru_solutions,
    steps_1_2_work,
    systems_down,
    table_rows,
    work,
    workshop_input,
)
from .example import EXAMPLE
from .plots import plot_efficient_curve, plot_stock_levels
from .raw_schema import (
    DepotMultiSiteSingleLRUMultiSRURawInput,
    ItemRawInput,
    SiteRawInput,
    SRURawInput,
    resolve,
)
from .schema import DepotMultiSiteSingleLRUMultiSRUInput, Site

SPEC = ModelSpec(
    name="depot_multi_site_single_lru_multi_sru",
    raw_input=DepotMultiSiteSingleLRUMultiSRURawInput,
    final_input=DepotMultiSiteSingleLRUMultiSRUInput,
    resolve=resolve,
    core_table=analytic_efficient_curve,
    table_rows=table_rows,
    work=work,
    precompute=precompute,
    postcheck=postcheck,
    availability_baskets=basket_for_availability_targets,
    plots={"efficient_curve": plot_efficient_curve, "stock_levels": plot_stock_levels},
    example=EXAMPLE,
    tabular=TabularLayout(DepotMultiSiteSingleLRUMultiSRURawInput, scalar_sheet="settings"),
)

__all__ = [
    "EXAMPLE",
    "SPEC",
    "DepotMultiSiteSingleLRUMultiSRUInput",
    "DepotMultiSiteSingleLRUMultiSRURawInput",
    "ItemRawInput",
    "SRURawInput",
    "Site",
    "SiteRawInput",
    "analytic_efficient_curve",
    "basket_for_availability_targets",
    "basket_for_target",
    "check_computable",
    "cost_cap_allowance",
    "depot_curves",
    "depot_lru_table",
    "depot_solutions",
    "depot_time",
    "efficient_curve",
    "lru_cost",
    "lru_demand_rate",
    "pipeline_means",
    "postcheck",
    "precompute",
    "raised_precision_needed",
    "resolve",
    "restricted_curves",
    "site_curve",
    "site_distribution",
    "site_spares_within",
    "site_tables",
    "sru_solutions",
    "steps_1_2_work",
    "systems_down",
    "table_rows",
    "work",
    "workshop_input",
]
