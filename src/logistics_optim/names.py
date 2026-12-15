"""Validation shared by the models' input schemas: names that label rows and
columns of the results, and prices against the cost cap."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping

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
    """A raw input's refusal of a `row` ("base") named like something else
    in the results: `reserved` says whose each such name is."""
    given = set(names)
    for name, owner in reserved.items():
        if name in given:
            raise PydanticCustomError(
                f"reserved_{column}", f"no {row} may be named {{name}}, the {owner}'s name", {"name": name}
            )


def check_unique(names: list[str], column: str, rows: str) -> None:
    """A final input's `ValueError` when two of its `rows` share a name."""
    if len(names) != len(set(names)):
        raise ValueError(f"{column} must be unique across {rows}")


def check_finite_spares(cost_cap: float, unit_costs: Iterable[float]) -> None:
    """`ValueError` unless `cost_cap` buys a finite number of spares at every price."""
    if not all(math.isfinite(cost_cap / unit_cost) for unit_cost in unit_costs):
        raise ValueError("cost_cap / unit_cost is not a finite number")
