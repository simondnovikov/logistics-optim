"""Availability: the expected fraction of systems that are up, not waiting
for any part.

Every model's core table has an `availability` column, computed by the
model's own formula, when its input gives `number_of_systems`; without a
fleet size there is no availability and the column is left out. The
availability-target lookups read that column.
"""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

from .checks import Check


def single_lru_availability(expected_backorders: pd.Series, number_of_systems: int) -> pd.Series:
    """`1 - expected_backorders / number_of_systems`, in the arithmetic of
    `expected_backorders` (`Decimal`s in the active decimal context). With
    one unit of a single LRU installed on each system, a backorder is an
    empty slot on a system of its own, and this counts every backorder as
    a system down. That is the share of systems up only when the
    backorders B never exceed the N systems. The models' pipelines (Poisson
    or negative binomial) have no limit on the units in them, so B can
    exceed N at every stock level, and this is below the share of systems
    up in the same pipeline, `1 - E[min(B, N)] / N`, on every row; the gap
    shrinks as N grows relative to the pipeline. It falls below zero where
    the expected backorders exceed `number_of_systems`."""
    return (1 - expected_backorders / number_of_systems).rename("availability")


def in_range_check(table: pd.DataFrame, item: str) -> Check:
    """The `info` postcheck saying that no value is out of its valid range,
    leaving out `availability` when `below_zero_checks` reports it."""
    if "availability" in table.columns and (table["availability"].astype(float) < 0).any():
        return Check("postcheck", item, "Every value but availability is within its valid range.", "", "info")
    return Check("postcheck", item, "Every value is within its valid range.", "", "info")


def below_zero_checks(table: pd.DataFrame, item: str) -> list[Check]:
    """A `warning` when `single_lru_availability` is below zero somewhere in
    `table`: more expected backorders than systems."""
    if "availability" not in table.columns:
        return []
    values = table["availability"].astype(float)
    below = values[values < 0]
    if below.empty:
        return []
    return [
        Check(
            "postcheck",
            item,
            f"availability is below 0 in {len(below)} of {len(values)} rows, the first at "
            f"{table.index.name or 'row'} {below.index[0]}, the lowest {float(below.min()):.4g}: the expected "
            "backorders exceed number_of_systems there.",
            "The model's pipeline has no limit on the units in it, so its backorders can exceed the systems they "
            "hold down, and 1 - expected_backorders / number_of_systems counts each of them as a system down. "
            "The values are kept as the model gives them; they meet no availability target. The share of "
            "systems up is higher than this column, there and, by less, on every other row: a model whose "
            "pipeline cannot hold more units than the fleet (a finite-fleet model, such as the catalogue's "
            "Model 7) counts it exactly.",
            "warning",
        )
    ]


def component_availability(
    expected_backorders: Any, installed: Any, qpa: int = 1, application_share: Any = 1.0, use_factor: Any = 1.0
) -> Any:
    """The Aircraft Availability Model's component availability (O'Malley
    1983, equation (2.4); (2.1) with `use_factor` 1): the probability that
    a system is not missing a unit of an item that has `installed` units
    over the fleet, `expected_backorders` of them on backorder, when the
    item is installed `qpa` times on `application_share` of the systems.
    Elementwise over arrays, in the arithmetic of its arguments (`Decimal`s
    in the active decimal context); no check that the result is a
    probability.

    The power `(1 - x) ** qpa`, x the share of slots empty, is taken as
    `exp(qpa * ln(1 - x))`, with `ln(1 - x)` computed without forming
    `1 - x` where x is small, so that a large `qpa` does not lose x to
    rounding (`1 - x` is 1 in doubles below about 1e-16)."""
    empty = use_factor * expected_backorders / installed
    return (1 - application_share) + application_share * _complement_power(empty, qpa)


def _complement_power(x: Any, qpa: int) -> Any:
    if isinstance(x, Decimal) or (isinstance(x, np.ndarray) and x.dtype == object):
        return np.frompyfunc(_decimal_complement_power, 2, 1)(x, qpa) if isinstance(x, np.ndarray) else (
            _decimal_complement_power(x, qpa)
        )
    # beyond 1 the formula is not a probability; the callers give those rows NaN or refuse them
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.exp(qpa * np.log1p(-x))


def _decimal_complement_power(x: Decimal, qpa: int) -> Decimal:
    if x >= 1:
        return (1 - x) ** qpa
    return (qpa * _decimal_log1m(x)).exp()


def _decimal_log1m(x: Decimal) -> Decimal:
    """ln(1 - x) for x < 1: the series -(x + x^2/2 + ...) where |x| is small,
    to the context's precision."""
    if x.is_nan() or abs(x) > Decimal("0.01"):
        return (1 - x).ln()
    total = Decimal(0)
    power = x
    k = 1
    while True:
        new = total - power / k
        if new == total:
            return total
        total = new
        power *= x
        k += 1


def aircraft_availability(
    item_backorders: pd.DataFrame,
    number_of_systems: int,
    quantity_per_system: Mapping[str, int] | None = None,
) -> pd.Series:
    """The Aircraft Availability Model's availability (O'Malley 1983,
    equations (2.1) and (2.5) with every item on every system and use
    factor 1; Sherbrooke's form): for each row of `item_backorders` (one
    column of expected backorders per item),
    `prod_j (1 - EBO_j / (N Z_j)) ** Z_j`, N = `number_of_systems` and Z_j
    the item's `quantity_per_system` (1 if not given). It assumes that the
    backorders of an item are spread at random over its N Z_j slots,
    independently between items, and that no unit is moved from one system
    to another (no cannibalization). NaN in a row where some item's
    backorders exceed its slots: its factor would be negative, where the
    formula takes EBO_j / (N Z_j) as the probability that a slot is
    empty."""
    quantity = quantity_per_system or {}
    unknown = set(quantity) - set(item_backorders.columns)
    if unknown:
        raise ValueError(f"quantity_per_system names items that item_backorders has no column for: {sorted(unknown)}")
    per_system = np.array([quantity.get(column, 1) for column in item_backorders.columns], dtype=float)
    backorders = item_backorders.astype(float).to_numpy()
    installed = number_of_systems * per_system
    availability = np.prod(component_availability(backorders, installed, per_system), axis=1)
    availability[(backorders > installed).any(axis=1)] = np.nan
    return pd.Series(availability, index=item_backorders.index, name="availability")


def insert_availability(table: pd.DataFrame, availability: pd.Series) -> pd.DataFrame:
    """`table`, changed in place, with `availability` as its column right
    after `expected_backorders`."""
    table.insert(table.columns.get_loc("expected_backorders") + 1, "availability", availability)
    return table
