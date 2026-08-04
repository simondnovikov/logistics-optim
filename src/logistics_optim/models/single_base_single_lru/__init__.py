"""Model 1 (Svanberg, "Optimization of spare part inventories on several
levels"): one base, one line-replaceable unit (LRU).

Source: literature/svanberg-sweden.md, Section 1, in the private
logistics-optim-web repo.
"""

from .compute import (
    backorder_table,
    basket_for_availability_targets,
    basket_for_target,
    optimal_stock_level,
)
from .raw_schema import SingleBaseSingleLRURawInput, resolve
from .schema import SingleBaseSingleLRUInput

__all__ = [
    "SingleBaseSingleLRUInput",
    "SingleBaseSingleLRURawInput",
    "backorder_table",
    "basket_for_availability_targets",
    "basket_for_target",
    "optimal_stock_level",
    "resolve",
]
