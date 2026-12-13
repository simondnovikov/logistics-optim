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


def log_component_availability(
    expected_backorders: Any, installed: Any, qpa: Any = 1, application_share: Any = 1.0, use_factor: Any = 1.0
) -> Any:
    """The natural logarithm of the Aircraft Availability Model's component
    availability (O'Malley 1983, equation (2.4); (2.1) with `use_factor`
    1): of the probability that a system is not missing a unit of an item
    that has `installed` units over the fleet, `expected_backorders` of them
    on backorder, when the item is installed `qpa` times on
    `application_share` of the systems. With x = `use_factor *
    expected_backorders / installed`, the share of slots empty, it is
    `qpa * ln(1 - x)`, and with a share b below 1
    `ln(1 + b * (exp(qpa * ln(1 - x)) - 1))`; `ln(1 + .)` and `exp(.) - 1`
    are taken without forming the sum near 0 (`log1p`, `expm1`; their
    series at raised precision), so that a large `qpa` or a small x keeps
    its digits. Elementwise over arrays, in the arithmetic of its arguments
    (`Decimal`s in the active decimal context): `-inf` where every slot is
    empty (x = 1, b = 1), NaN where x > 1, and no other check."""
    empty = use_factor * expected_backorders / installed
    if _in_decimal(empty):
        log_power = qpa * _elementwise(decimal_log1p, -empty)
        if application_share == 1:
            return log_power
        return _elementwise(decimal_log1p, application_share * _elementwise(decimal_expm1, log_power))
    # beyond 1 the formula is not a probability; the callers give those rows NaN or refuse them
    with np.errstate(divide="ignore", invalid="ignore"):
        log_power = qpa * np.log1p(-empty)
        if application_share == 1:
            return log_power
        return np.log1p(application_share * np.expm1(log_power))


def component_availability(
    expected_backorders: Any, installed: Any, qpa: Any = 1, application_share: Any = 1.0, use_factor: Any = 1.0
) -> Any:
    """`exp(log_component_availability(...))`: equation (2.4) as a plain
    probability, for a caller that needs the value itself."""
    log = log_component_availability(expected_backorders, installed, qpa, application_share, use_factor)
    if _in_decimal(log):
        return _elementwise(Decimal.exp, log)
    return np.exp(log)


def _in_decimal(value: Any) -> bool:
    return isinstance(value, Decimal) or (isinstance(value, np.ndarray) and value.dtype == object)


def _elementwise(function: Any, value: Any) -> Any:
    return np.frompyfunc(function, 1, 1)(value) if isinstance(value, np.ndarray) else function(value)


# where |z| is below this, ln(1 + z) and exp(z) - 1 are summed as their series
SERIES_BELOW = Decimal("0.01")


def decimal_log1p(z: Decimal) -> Decimal:
    """ln(1 + z) to the context's precision: the series z - z^2/2 + ...
    where |z| is small, so that 1 + z does not lose z's digits."""
    if z.is_nan() or abs(z) >= SERIES_BELOW:
        return (1 + z).ln()
    total = Decimal(0)
    power = z
    k = 1
    while True:
        new = total + power / k
        if new == total:
            return total
        total = new
        power *= -z
        k += 1


def decimal_expm1(y: Decimal) -> Decimal:
    """exp(y) - 1 to the context's precision: the series y + y^2/2! + ...
    where |y| is small, so that exp(y) does not round to 1."""
    if y.is_nan() or abs(y) >= SERIES_BELOW:
        return y.exp() - 1
    total = Decimal(0)
    term = y
    k = 1
    while True:
        new = total + term
        if new == total:
            return total
        total = new
        k += 1
        term = term * y / k


def log_aircraft_availability(
    item_backorders: pd.DataFrame,
    number_of_systems: int,
    quantity_per_system: Mapping[str, int] | None = None,
) -> pd.Series:
    """The natural logarithm of the Aircraft Availability Model's
    availability (O'Malley 1983, equations (2.1) and (2.5) with every item
    on every system and use factor 1; Sherbrooke's form): for each row of
    `item_backorders` (one column of expected backorders per item), the sum
    over items of `Z_j * ln(1 - EBO_j / (N Z_j))`, N = `number_of_systems`
    and Z_j the item's `quantity_per_system` (1 if not given); the product
    of the items' factors is carried as this sum. It assumes that the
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
    log = np.sum(log_component_availability(backorders, installed, per_system), axis=1)
    log[(backorders > installed).any(axis=1)] = np.nan
    return pd.Series(log, index=item_backorders.index, name="log_availability")


def aircraft_availability(
    item_backorders: pd.DataFrame,
    number_of_systems: int,
    quantity_per_system: Mapping[str, int] | None = None,
) -> pd.Series:
    """`exp(log_aircraft_availability(...))`, the availability itself,
    exponentiated once per row after the items' logarithms are summed."""
    log = log_aircraft_availability(item_backorders, number_of_systems, quantity_per_system)
    return np.exp(log).rename("availability")


def insert_availability(table: pd.DataFrame, availability: pd.Series) -> pd.DataFrame:
    """`table`, changed in place, with `availability` as its column right
    after `expected_backorders`."""
    table.insert(table.columns.get_loc("expected_backorders") + 1, "availability", availability)
    return table
