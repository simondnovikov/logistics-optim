"""Availability: the expected fraction of systems that are up, not waiting
for any part.

Every model's core table has an `availability` column, computed by the
model's own formula, when its input gives `number_of_systems`; without a
fleet size there is no availability and the column is left out. The
availability-target lookups read that column.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def single_lru_availability(expected_backorders: pd.Series, number_of_systems: int) -> pd.Series:
    """`1 - expected_backorders / number_of_systems`, in the arithmetic of
    `expected_backorders` (`Decimal`s in the active decimal context). The
    expected fraction of systems up when each system has one unit of a
    single LRU installed: a backorder is an empty slot, and with one slot
    per system every backorder holds down a system of its own. Below zero
    where the expected backorders exceed `number_of_systems`, which the
    models' infinite-source pipelines allow."""
    return (1 - expected_backorders / number_of_systems).rename("availability")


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
    per_system = np.array([quantity.get(column, 1) for column in item_backorders.columns], dtype=float)
    empty_share = item_backorders.astype(float).to_numpy() / (number_of_systems * per_system)
    factors = 1 - empty_share
    availability = np.prod(factors**per_system, axis=1)
    availability[(factors < 0).any(axis=1)] = np.nan
    return pd.Series(availability, index=item_backorders.index, name="availability")


def insert_availability(table: pd.DataFrame, availability: pd.Series) -> pd.DataFrame:
    """`table`, changed in place, with `availability` as its column right
    after `expected_backorders`."""
    table.insert(table.columns.get_loc("expected_backorders") + 1, "availability", availability)
    return table
