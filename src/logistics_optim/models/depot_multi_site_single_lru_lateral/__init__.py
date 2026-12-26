"""Model 6 (Sherbrooke, "Multi-Echelon Inventory Systems with Lateral
Supply: A Technical Note", LMI, 1988): Model 3's central depot and several
sites, one line-replaceable unit (LRU), with lateral supply between sites.

Source: Chapter 3 of the report, equations 3-1 and 3-2.
"""

from logistics_optim.registry import ModelSpec
from logistics_optim.tabular import TabularLayout

from .compute import (
    analytic_lateral_curve,
    average_site_demand,
    basket_for_availability_targets,
    basket_for_target,
    check_computable,
    check_interpolation_defined,
    depot_repair_and_transit_time,
    interpolation_parameter,
    interpolation_value,
    lateral_curve,
    max_total_stock,
    order_and_shipping_time,
    pipeline_means,
    pooled_pipeline_mean,
    pooled_table,
    postcheck,
    precompute,
    raised_precision_needed,
    split_expected_backorders,
    table_rows,
    work,
)
from .example import EXAMPLE
from .plots import (
    plot_efficient_curve,
    plot_lateral_bounds,
    plot_stock_levels_by_location,
)
from .raw_schema import DepotMultiSiteSingleLRULateralRawInput, resolve
from .schema import DepotMultiSiteSingleLRULateralInput

SPEC = ModelSpec(
    name="depot_multi_site_single_lru_lateral",
    raw_input=DepotMultiSiteSingleLRULateralRawInput,
    final_input=DepotMultiSiteSingleLRULateralInput,
    resolve=resolve,
    core_table=analytic_lateral_curve,
    table_rows=table_rows,
    work=work,
    precompute=precompute,
    postcheck=postcheck,
    availability_baskets=basket_for_availability_targets,
    plots={
        "lateral_bounds": plot_lateral_bounds,
        "efficient_curve": plot_efficient_curve,
        "stock_levels_by_location": plot_stock_levels_by_location,
    },
    example=EXAMPLE,
    tabular=TabularLayout(DepotMultiSiteSingleLRULateralRawInput, scalar_sheet="settings"),
)

__all__ = [
    "EXAMPLE",
    "SPEC",
    "DepotMultiSiteSingleLRULateralInput",
    "DepotMultiSiteSingleLRULateralRawInput",
    "analytic_lateral_curve",
    "average_site_demand",
    "basket_for_availability_targets",
    "basket_for_target",
    "check_computable",
    "check_interpolation_defined",
    "depot_repair_and_transit_time",
    "interpolation_parameter",
    "interpolation_value",
    "lateral_curve",
    "max_total_stock",
    "order_and_shipping_time",
    "pipeline_means",
    "pooled_pipeline_mean",
    "pooled_table",
    "postcheck",
    "precompute",
    "raised_precision_needed",
    "resolve",
    "split_expected_backorders",
    "table_rows",
    "work",
]
