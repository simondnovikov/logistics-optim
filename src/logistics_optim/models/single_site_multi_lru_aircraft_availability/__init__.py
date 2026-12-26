"""Model 8 (O'Malley, "The Aircraft Availability Model", 1983): one
aircraft type with product variants, several items installed with a quantity per
aircraft on a share of each product variant; aircraft availability by the product
formula, and the shopping list that buys the most availability per dollar.

Source: Chapters 2 and 3 and Appendix C of the report.
"""

from logistics_optim.availability import (
    component_availability,
    log_component_availability,
)
from logistics_optim.registry import ModelSpec
from logistics_optim.tabular import TabularLayout

from .compute import (
    analytic_shopping_list,
    basket_for_availability_targets,
    beyond_doubles,
    beyond_largest_double,
    check_slots,
    component_tables,
    convexified_segments,
    installed_units,
    item_tables,
    log_availability_rate,
    log_item_availability,
    postcheck,
    precompute,
    runs_in_decimal,
    shopping_list,
    table_rows,
    use_factors,
    work,
)
from .example import EXAMPLE
from .plots import plot_availability_curve, plot_stock_levels_by_item
from .raw_schema import (
    AircraftAvailabilityRawInput,
    ApplicationRawInput,
    ItemRawInput,
    ProductVariantRawInput,
    resolve,
)
from .schema import AircraftAvailabilityInput, Application, Item, ProductVariant

SPEC = ModelSpec(
    name="single_site_multi_lru_aircraft_availability",
    raw_input=AircraftAvailabilityRawInput,
    final_input=AircraftAvailabilityInput,
    resolve=resolve,
    core_table=analytic_shopping_list,
    table_rows=table_rows,
    work=work,
    precompute=precompute,
    postcheck=postcheck,
    availability_baskets=basket_for_availability_targets,
    plots={"availability_curve": plot_availability_curve, "stock_levels_by_item": plot_stock_levels_by_item},
    example=EXAMPLE,
    tabular=TabularLayout(AircraftAvailabilityRawInput, scalar_sheet="settings"),
)

__all__ = [
    "EXAMPLE",
    "SPEC",
    "AircraftAvailabilityInput",
    "AircraftAvailabilityRawInput",
    "Application",
    "ApplicationRawInput",
    "Item",
    "ItemRawInput",
    "ProductVariant",
    "ProductVariantRawInput",
    "analytic_shopping_list",
    "basket_for_availability_targets",
    "beyond_doubles",
    "beyond_largest_double",
    "check_slots",
    "component_availability",
    "component_tables",
    "convexified_segments",
    "installed_units",
    "item_tables",
    "log_availability_rate",
    "log_component_availability",
    "log_item_availability",
    "postcheck",
    "precompute",
    "resolve",
    "runs_in_decimal",
    "shopping_list",
    "table_rows",
    "use_factors",
    "work",
]
