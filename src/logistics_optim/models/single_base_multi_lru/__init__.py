"""Model 2 (Svanberg, "Optimization of spare part inventories on several
levels"): one base, several independent line-replaceable units (LRUs),
allocated via the Marginal Allocation Algorithm.

Source: literature/svanberg-sweden.md, Section 2, in the private
logistics-optim-web repo.
"""

from .compute import (
    analytic_efficient_solutions,
    basket_for_availability_targets,
    basket_for_target,
    efficient_solutions,
    item_tables,
    optimal_solution,
)
from .raw_schema import SingleBaseMultiLRURawInput, resolve
from .schema import LRUItem, SingleBaseMultiLRUInput

__all__ = [
    "LRUItem",
    "SingleBaseMultiLRUInput",
    "SingleBaseMultiLRURawInput",
    "analytic_efficient_solutions",
    "basket_for_availability_targets",
    "basket_for_target",
    "efficient_solutions",
    "item_tables",
    "optimal_solution",
    "resolve",
]
