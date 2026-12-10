"""Organization-facing input for Model 2, and its resolution into the
model-ready `SingleBaseMultiLRUInput`.

Each item reuses Model 1's own raw schema and `resolve()` directly — the
per-item unit conversion and arrival-rate derivation are identical to Model
1, just repeated once per LRU.
"""

from __future__ import annotations

from collections import Counter
from typing import get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic_core import ErrorDetails, InitErrorDetails, PydanticCustomError
from pydantic_core.core_schema import ErrorType

from ..single_base_single_lru.raw_schema import SingleBaseSingleLRURawInput
from ..single_base_single_lru.raw_schema import resolve as resolve_item
from ..single_base_single_lru.schema import SingleBaseSingleLRUInput
from .schema import LRUItem, SingleBaseMultiLRUInput


class SingleBaseMultiLRURawInput(BaseModel):
    """Raw organization input for Model 2: one `SingleBaseSingleLRURawInput`
    per LRU (see that class for the alternative arrival-rate paths),
    plus a shared cost cap and fleet size.
    """

    model_config = ConfigDict(allow_inf_nan=False)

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

    @field_validator("items")
    @classmethod
    def _item_names_differ(
        cls, items: list[SingleBaseSingleLRURawInput]
    ) -> list[SingleBaseSingleLRURawInput]:
        counts = Counter(item.item_name for item in items)
        repeated = sorted(name for name, count in counts.items() if count > 1)
        if repeated:
            raise PydanticCustomError(
                "repeated_item_name",
                "item_name must differ between items; repeated: {names}",
                {"names": ", ".join(repeated)},
            )
        return items


def _resolve_item(index: int, item: SingleBaseSingleLRURawInput) -> SingleBaseSingleLRUInput:
    """Model 1's `resolve()`, with a refusal located at the item, as a
    validation error of the raw input would be."""
    try:
        return resolve_item(item)
    except ValidationError as error:
        raise ValidationError.from_exception_data(
            SingleBaseMultiLRURawInput.__name__, [_at_item(e, index) for e in error.errors()]
        ) from error


_BUILT_IN_ERRORS = frozenset(get_args(ErrorType))


def _at_item(error: ErrorDetails, index: int) -> InitErrorDetails:
    """The error, located at the item. A built-in type is rebuilt by name
    with its `ctx`; any other error, or one whose name only looks built-in,
    keeps its type name and message, not its `ctx`."""
    loc = ("items", index, *error["loc"])
    if error["type"] in _BUILT_IN_ERRORS:
        details: InitErrorDetails = {"type": error["type"], "loc": loc, "input": error["input"]}
        if "ctx" in error:
            details["ctx"] = error["ctx"]
        try:
            (rebuilt,) = ValidationError.from_exception_data("", [details]).errors()
            if rebuilt["msg"] == error["msg"]:
                return details
        except (KeyError, TypeError, ValueError):
            pass
    return {"type": PydanticCustomError(error["type"], error["msg"]), "loc": loc, "input": error["input"]}


def resolve(raw: SingleBaseMultiLRURawInput) -> SingleBaseMultiLRUInput:
    """Resolve each item via Model 1's `resolve()`, then assemble the
    Model 2 input, auto-computing `cost_cap` (sum of each item's own
    generous-horizon cost) if omitted."""
    resolved_items = [_resolve_item(index, item) for index, item in enumerate(raw.items)]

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
