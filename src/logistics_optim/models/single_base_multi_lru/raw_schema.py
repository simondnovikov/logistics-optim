"""Organization-facing input for Model 2, and its resolution into the
model-ready `SingleBaseMultiLRUInput`.

Each item is Model 1's own raw schema with the existing quantity added, and
reuses its `resolve()` directly — the per-item unit conversion and
demand-rate derivation are identical to Model 1, just repeated once per LRU.
"""

from __future__ import annotations

from typing import get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import ErrorDetails, InitErrorDetails, PydanticCustomError
from pydantic_core.core_schema import ErrorType

from ...names import above_horizon, default_cost_cap, refuse_repeated
from ..single_base_single_lru.raw_schema import SingleBaseSingleLRURawInput
from ..single_base_single_lru.raw_schema import resolve as resolve_item
from ..single_base_single_lru.schema import SingleBaseSingleLRUInput
from .schema import LRUItem, SingleBaseMultiLRUInput


class ItemRawInput(SingleBaseSingleLRURawInput):
    """One LRU, as a row of the `items` sheet: Model 1's raw input (see that
    class for the alternative demand-rate paths) and the existing quantity."""

    existing_quantity: int = Field(
        default=0,
        ge=0,
        description=(
            "Spares already owned; the shopping list starts from them and buys more. A max_stock_level left blank is "
            "at least this."
        ),
    )

    @model_validator(mode="after")
    def _starts_within_its_table(self) -> ItemRawInput:
        if self.max_stock_level is not None:
            message = above_horizon(self.item_name, self.existing_quantity, self.max_stock_level)
            if message:
                raise PydanticCustomError("stock_above_horizon", "{message}", {"message": message})
        return self


class SingleBaseMultiLRURawInput(BaseModel):
    """Raw organization input for Model 2: one `ItemRawInput` per LRU, plus
    a shared cost cap and fleet size.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[ItemRawInput] = Field(min_length=2)
    cost_cap: float | None = Field(
        default=None,
        gt=0,
        description=(
            "C^max, for what is bought; if omitted, the cost of buying every item from its existing quantity up to its "
            "max_stock_level."
        ),
    )
    number_of_systems: int | None = Field(
        default=None,
        gt=0,
        description="Shared fleet size, for the availability column and targets.",
    )

    @field_validator("items")
    @classmethod
    def _item_names_differ(cls, items: list[ItemRawInput]) -> list[ItemRawInput]:
        refuse_repeated([item.item_name for item in items], "item_name", "items")
        return items


def _resolve_item(index: int, item: ItemRawInput) -> SingleBaseSingleLRUInput:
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
    """The error located at the item; one not rebuilt by name keeps its type name and message, not its `ctx`."""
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
    Model 2 input. If omitted, an item's `max_stock_level` is Model 1's
    default or its existing quantity, the larger, and `cost_cap` the cost of
    buying every item from its existing quantity up to its `max_stock_level`."""
    items = []
    for index, raw_item in enumerate(raw.items):
        item = _resolve_item(index, raw_item)
        items.append(
            LRUItem(
                item_name=item.item_name,
                demand_rate=item.demand_rate,
                repair_turnaround_time=item.repair_turnaround_time,
                unit_price=item.unit_price,
                # Model 1's default may be below the existing quantity; one that is given is not
                max_stock_level=max(item.max_stock_level, raw_item.existing_quantity),
                existing_quantity=raw_item.existing_quantity,
                start_at_pipeline_mean=raw_item.start_at_pipeline_mean,
            )
        )

    cost_cap = raw.cost_cap
    if cost_cap is None:
        # at least one unit's price, for items that start at their horizon
        cost_cap = default_cost_cap(
            [(item.item_name, item.max_stock_level - item.existing_quantity, item.unit_price) for item in items],
            add=sum,
        ) or min(item.unit_price for item in items)

    return SingleBaseMultiLRUInput(
        items=items,
        cost_cap=cost_cap,
        number_of_systems=raw.number_of_systems,
    )
