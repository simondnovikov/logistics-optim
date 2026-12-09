"""Organization-facing input for Model 2, and its resolution into the
model-ready `SingleBaseMultiLRUInput`.

Each item reuses Model 1's own raw schema and `resolve()` directly — the
per-item unit conversion and arrival-rate derivation are identical to Model
1, just repeated once per LRU.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..single_base_single_lru.raw_schema import SingleBaseSingleLRURawInput
from ..single_base_single_lru.raw_schema import resolve as resolve_item
from .schema import LRUItem, SingleBaseMultiLRUInput


class SingleBaseMultiLRURawInput(BaseModel):
    """Raw organization input for Model 2: one `SingleBaseSingleLRURawInput`
    per LRU (see that class for the direct-vs-derived arrival-rate paths),
    plus a shared cost cap and fleet size.
    """

    items: list[SingleBaseSingleLRURawInput] = Field(min_length=2)
    cost_cap: float | None = Field(
        default=None,
        gt=0,
        description="C^max; auto-computed from each item's own resolved horizon if omitted.",
    )
    number_of_systems: int | None = Field(
        default=None,
        gt=0,
        description="Shared fleet size, used only by availability-target lookups.",
    )


def resolve(raw: SingleBaseMultiLRURawInput) -> SingleBaseMultiLRUInput:
    """Resolve each item via Model 1's `resolve()`, then assemble the
    Model 2 input, auto-computing `cost_cap` (sum of each item's own
    generous-horizon cost) if omitted."""
    resolved_items = [resolve_item(item) for item in raw.items]

    cost_cap = raw.cost_cap
    if cost_cap is None:
        cost_cap = sum(item.max_stock_level * item.unit_cost for item in resolved_items)

    return SingleBaseMultiLRUInput(
        items=[
            LRUItem(
                item_name=item.item_name,
                arrival_rate=item.arrival_rate,
                mean_repair_time=item.mean_repair_time,
                unit_cost=item.unit_cost,
                max_stock_level=item.max_stock_level,
            )
            for item in resolved_items
        ],
        cost_cap=cost_cap,
        number_of_systems=raw.number_of_systems,
    )
