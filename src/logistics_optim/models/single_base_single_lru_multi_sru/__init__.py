"""Model 4 (Svanberg, "Optimization of spare part inventories on several
levels"): one base, one line-replaceable unit (LRU) repaired by replacing
one of several shop-replaceable units (SRUs), under the METRIC or
VARI-METRIC approximation.

Source: Section 4 of the paper.
"""

from logistics_optim.registry import ModelSpec
from logistics_optim.tabular import TabularLayout

from .compute import (
    analytic_efficient_curve,
    basket_for_availability_targets,
    basket_for_target,
    check_computable,
    efficient_curve,
    lru_arrival_rate,
    lru_spares_within,
    lru_stock_column,
    lru_table,
    max_sru_stock,
    pipeline_means,
    postcheck,
    precompute,
    raised_precision_needed,
    restricted_curves,
    sru_solutions,
    sru_steps,
    sru_tables,
    table_rows,
    work,
)
from .example import EXAMPLE
from .plots import plot_efficient_curve, plot_stock_levels_by_item
from .raw_schema import (
    ItemRawInput,
    SingleBaseSingleLRUMultiSRURawInput,
    SRURawInput,
    resolve,
    sru_arrival_rates,
)
from .schema import SRU, SingleBaseSingleLRUMultiSRUInput

SPEC = ModelSpec(
    name="single_base_single_lru_multi_sru",
    raw_input=SingleBaseSingleLRUMultiSRURawInput,
    final_input=SingleBaseSingleLRUMultiSRUInput,
    resolve=resolve,
    core_table=analytic_efficient_curve,
    table_rows=table_rows,
    work=work,
    precompute=precompute,
    postcheck=postcheck,
    availability_baskets=basket_for_availability_targets,
    plots={"efficient_curve": plot_efficient_curve, "stock_levels_by_item": plot_stock_levels_by_item},
    example=EXAMPLE,
    tabular=TabularLayout(SingleBaseSingleLRUMultiSRURawInput, scalar_sheet="settings"),
)

__all__ = [
    "EXAMPLE",
    "SPEC",
    "SRU",
    "ItemRawInput",
    "SRURawInput",
    "SingleBaseSingleLRUMultiSRUInput",
    "SingleBaseSingleLRUMultiSRURawInput",
    "analytic_efficient_curve",
    "basket_for_availability_targets",
    "basket_for_target",
    "check_computable",
    "efficient_curve",
    "lru_arrival_rate",
    "lru_spares_within",
    "lru_stock_column",
    "lru_table",
    "max_sru_stock",
    "pipeline_means",
    "postcheck",
    "precompute",
    "raised_precision_needed",
    "resolve",
    "restricted_curves",
    "sru_arrival_rates",
    "sru_solutions",
    "sru_steps",
    "sru_tables",
    "table_rows",
    "work",
]
