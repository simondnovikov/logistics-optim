"""Model 7 (Gross, Miller & Soland, "A Closed Queueing Network Model for
Multi-Echelon Repairable Item Provisioning", 1981): a finite fleet, one
LRU, spares and a finite number of repair channels at the base and at the
depot, as a closed queueing network in product form.

Source: Sections 4-7 of the report.
"""

from logistics_optim.registry import ModelSpec
from logistics_optim.tabular import TabularLayout

from .compute import (
    analytic_efficient_designs,
    basket_for_availability_targets,
    box,
    cheapest_designs,
    check_computable,
    design_table,
    efficient_designs,
    expectations,
    log_relative_utilizations,
    postcheck,
    precompute,
    table_rows,
    work,
)
from .example import EXAMPLE
from .plots import plot_availability, plot_designs, plot_efficient_curve
from .raw_schema import FiniteFleetRepairChannelsRawInput, default_bounds, resolve
from .schema import FiniteFleetRepairChannelsInput

SPEC = ModelSpec(
    name="finite_fleet_repair_channels",
    raw_input=FiniteFleetRepairChannelsRawInput,
    final_input=FiniteFleetRepairChannelsInput,
    resolve=resolve,
    core_table=analytic_efficient_designs,
    table_rows=table_rows,
    work=work,
    precompute=precompute,
    postcheck=postcheck,
    availability_baskets=basket_for_availability_targets,
    plots={"efficient_curve": plot_efficient_curve, "designs": plot_designs, "availability": plot_availability},
    example=EXAMPLE,
    tabular=TabularLayout(FiniteFleetRepairChannelsRawInput, scalar_sheet="items"),
)

__all__ = [
    "EXAMPLE",
    "SPEC",
    "FiniteFleetRepairChannelsInput",
    "FiniteFleetRepairChannelsRawInput",
    "analytic_efficient_designs",
    "basket_for_availability_targets",
    "box",
    "cheapest_designs",
    "check_computable",
    "default_bounds",
    "design_table",
    "efficient_designs",
    "expectations",
    "log_relative_utilizations",
    "postcheck",
    "precompute",
    "resolve",
    "table_rows",
    "work",
]
