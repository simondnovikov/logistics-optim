"""Validation shared by the models' input schemas: names that label rows and
columns of the results, a word in any case, prices against the cost cap, and
the cost cap's default."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from pydantic_core import PydanticCustomError


def repeated(names: Iterable[str]) -> list[str]:
    """The names given more than once, sorted."""
    return sorted(name for name, count in Counter(names).items() if count > 1)


def refuse_repeated(names: Iterable[str], column: str, rows: str) -> None:
    """A raw input's refusal of a `column` value given on more than one of
    its `rows` ("items"), listing them."""
    again = repeated(names)
    if again:
        raise PydanticCustomError(
            f"repeated_{column}",
            f"{column} must differ between {rows}; repeated: {{names}}",
            {"names": ", ".join(again)},
        )


def refuse_reserved(names: Iterable[str], column: str, row: str, reserved: Mapping[str, str]) -> None:
    """A raw input's refusal of a `row` ("site") named like something else
    in the results: `reserved` says whose each such name is."""
    given = set(names)
    for name, owner in reserved.items():
        if name in given:
            raise PydanticCustomError(
                f"reserved_{column}", f"no {row} may be named {{name}}, the {owner}'s name", {"name": name}
            )


def distinct_item_names(items: list[Any]) -> list[Any]:
    """A raw input's `items`, refused where two share a name."""
    refuse_repeated([item.item_name for item in items], "item_name", "items")
    return items


def in_any_case(value: Any) -> Any:
    """A raw input's word as its column lists it, in small letters without spaces around it; anything else as it is."""
    return value.strip().lower() if isinstance(value, str) else value


def check_unique(names: list[str], column: str, rows: str) -> None:
    """A final input's `ValueError` when two of its `rows` share a name."""
    if len(names) != len(set(names)):
        raise ValueError(f"{column} must be unique across {rows}")


def above_horizon(item_name: str, existing_quantity: int, max_stock_level: int) -> str | None:
    """Why the item cannot start at `existing_quantity`, None where it can."""
    if existing_quantity <= max_stock_level:
        return None
    return (
        f"{item_name}: its existing quantity, {existing_quantity}, is above its max_stock_level, {max_stock_level}, the "
        "most to consider of it"
    )


def check_within_horizon(item_name: str, existing_quantity: int, max_stock_level: int) -> None:
    """A final input's `ValueError` when an item's existing quantity is above its `max_stock_level`."""
    message = above_horizon(item_name, existing_quantity, max_stock_level)
    if message:
        raise ValueError(message)


def check_finite_spares(cost_cap: float, unit_prices: Iterable[float]) -> None:
    """`ValueError` unless `cost_cap` buys a finite number of spares at every price."""
    if not all(math.isfinite(cost_cap / unit_price) for unit_price in unit_prices):
        raise ValueError("cost_cap / unit_price is not a finite number")


def default_cost_cap(
    items: Sequence[tuple[str, int, float]], add: Callable[[list[float]], float] = math.fsum
) -> float:
    """The cost of buying each `(item_name, units, unit_price)`, totalled by
    `add`: a `ValueError` naming the item, or the total, that is not a
    finite double."""
    blank = "cost_cap is left blank, and its default, the cost of buying"
    advice = "give cost_cap, or a lower max_stock_level"
    costs = []
    for name, units, unit_price in items:
        try:
            cost = units * unit_price
        except OverflowError:
            cost = math.inf
        if not math.isfinite(cost):
            raise ValueError(f"{name}: {blank} this item up to its max_stock_level, is not a finite number; {advice}")
        costs.append(cost)
    try:
        total = add(costs)
    except OverflowError:
        total = math.inf
    if not math.isfinite(total):
        raise ValueError(
            f"{blank} every item up to its max_stock_level, is not a finite number: each item's cost is, "
            f"their total is not; {advice}"
        )
    return total
