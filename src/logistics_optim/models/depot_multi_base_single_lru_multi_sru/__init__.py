"""Model 5 (Svanberg, "Optimization of spare part inventories on several
levels"): a central depot with the workshop and several bases, one
line-replaceable unit (LRU) repaired by replacing one of several
shop-replaceable units (SRUs), under the METRIC approximation.

Source: Section 5 of the paper; Section 5.1, several LRU types each with its
SRUs, is Model 11.
"""

from logistics_optim.registry import ModelSpec
from logistics_optim.tabular import TabularLayout

from .compute import (
    analytic_efficient_curve,
    base_curve,
    base_distribution,
    base_spares_within,
    base_tables,
    basket_for_availability_targets,
    basket_for_target,
    check_computable,
    cost_cap_allowance,
    depot_curves,
    depot_lru_table,
    depot_solutions,
    depot_time,
    efficient_curve,
    lru_arrival_rate,
    lru_cost,
    pipeline_means,
    postcheck,
    precompute,
    raised_precision_needed,
    restricted_curves,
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
    BaseRawInput,
    DepotMultiBaseSingleLRUMultiSRURawInput,
    ItemRawInput,
    SRURawInput,
    resolve,
)
from .schema import Base, DepotMultiBaseSingleLRUMultiSRUInput

SPEC = ModelSpec(
    name="depot_multi_base_single_lru_multi_sru",
    raw_input=DepotMultiBaseSingleLRUMultiSRURawInput,
    final_input=DepotMultiBaseSingleLRUMultiSRUInput,
    resolve=resolve,
    core_table=analytic_efficient_curve,
    table_rows=table_rows,
    work=work,
    precompute=precompute,
    postcheck=postcheck,
    availability_baskets=basket_for_availability_targets,
    plots={"efficient_curve": plot_efficient_curve, "stock_levels": plot_stock_levels},
    example=EXAMPLE,
    tabular=TabularLayout(DepotMultiBaseSingleLRUMultiSRURawInput, scalar_sheet="settings"),
)

__all__ = [
    "EXAMPLE",
    "SPEC",
    "Base",
    "BaseRawInput",
    "DepotMultiBaseSingleLRUMultiSRUInput",
    "DepotMultiBaseSingleLRUMultiSRURawInput",
    "ItemRawInput",
    "SRURawInput",
    "analytic_efficient_curve",
    "base_curve",
    "base_distribution",
    "base_spares_within",
    "base_tables",
    "basket_for_availability_targets",
    "basket_for_target",
    "check_computable",
    "cost_cap_allowance",
    "depot_curves",
    "depot_lru_table",
    "depot_solutions",
    "depot_time",
    "efficient_curve",
    "lru_arrival_rate",
    "lru_cost",
    "pipeline_means",
    "postcheck",
    "precompute",
    "raised_precision_needed",
    "resolve",
    "restricted_curves",
    "sru_solutions",
    "steps_1_2_work",
    "systems_down",
    "table_rows",
    "work",
    "workshop_input",
]
