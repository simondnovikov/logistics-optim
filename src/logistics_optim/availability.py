"""Availability: the expected fraction of systems that are up, not waiting
for any part.

Every model's core table has an `availability` column, computed by the
model's own formula, when its input gives `number_of_systems`; without a
fleet size there is no availability and the column is left out. The
availability-target lookups read that column.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal

import numpy as np
import pandas as pd

from .checks import Check, out_of_range

# availability may fall below its bound 1 - EBO / N by this many units in the last place of 1
ROUNDING_ULPS = 64


def single_lru_availability(expected_backorders: pd.Series, number_of_systems: int) -> pd.Series:
    """`1 - expected_backorders / number_of_systems`, in the arithmetic of
    `expected_backorders` (`Decimal`s in the active decimal context): every
    backorder counted as a system down. Model 6 uses it, having only the
    expected backorders under lateral supply and no distribution of them,
    and Model 7, whose finite fleet keeps the backorders B at most the N
    systems, so that there it is the share of systems up exactly. Where B
    can exceed N, as in a pipeline with no limit on the units in it, it is
    below `1 - E[min(B, N)] / N` wherever P(B > N) > 0, and below zero
    where the expected backorders exceed `number_of_systems`."""
    return (1 - expected_backorders / number_of_systems).rename("availability")


def share_up_availability(systems_down: pd.Series, number_of_systems: int) -> pd.Series:
    """The expected share of systems up, `1 - systems_down /
    number_of_systems`, from E[min(B, N)], the expected systems down (one
    unit of a single LRU on each system: a backorder is an empty slot,
    and at most the N systems are down). In the arithmetic of
    `systems_down`; in [0, 1] wherever it is in [0, N]."""
    return (1 - systems_down / number_of_systems).rename("availability")


def expected_backorders_beyond(
    next_p: Callable[[int, object], object], p: object, r: object, ebo: object, stock: int, number_of_systems: int
) -> list:
    """EBO at stock levels max(stock + 1, N)..stock + N, continuing a
    backorder table's recursions from its last row, `stock`, with that
    row's P(X = stock) `p`, P(X > stock) `r` and EBO `ebo`: P(X = k + 1) is
    `next_p(k, P(X = k))`, the table's own step, then R and EBO as in Model
    1's recursions. Only the levels `systems_down_from_backorders` reads are
    kept, so memory does not grow with N. In the arithmetic of the values
    (in the active decimal context for `Decimal`s)."""
    keep_from = max(stock + 1, number_of_systems)
    kept = []
    for k in range(stock, stock + number_of_systems):
        p = next_p(k, p)
        ebo, r = ebo - r, r - p
        if k + 1 >= keep_from:
            kept.append(ebo)
    return kept


def systems_down_from_backorders(expected_backorders: Sequence, beyond: Sequence, number_of_systems: int) -> list:
    """E[min(B(s), N)] for every stock level s of one pipeline's backorder
    table, B(s) = (X - s)+ for the number X in the pipeline: EBO(s) -
    EBO(s + N), since (X - s)+ - (X - s - N)+ = min((X - s)+, N) for any
    distribution of X. `expected_backorders` is the table's EBO(s), `beyond`
    its EBO at the levels past the table that this reads
    (`expected_backorders_beyond`). In the arithmetic of the values."""
    ebo = list(expected_backorders)
    shifted = ebo[number_of_systems:] + list(beyond)
    return [low - high for low, high in zip(ebo, shifted, strict=True)]


def backorder_distribution(p: Sequence, shortage_prob: Sequence, stock: int, number_of_systems: int) -> np.ndarray:
    """P(B = k) for k = 0..N-1, B = (X - stock)+, from one pipeline's
    backorder table: P(X = k) (`p`) and P(X > k) (`shortage_prob`), which
    need rows up to stock + N - 1. P(B = 0) is P(X <= stock), P(B = k)
    for k >= 1 is P(X = stock + k). In the arithmetic of the values."""
    p = np.asarray(p)
    head = np.array([1 - shortage_prob[stock]], dtype=p.dtype)
    return np.concatenate([head, p[stock + 1 : stock + number_of_systems]])


def total_backorder_distribution(distributions: Sequence[np.ndarray], number_of_systems: int) -> np.ndarray:
    """P(B = k) for k = 0..N-1 of the sum B of independent backorders, each
    given by its P(B_j = k) for k = 0..N-1 (`backorder_distribution`): their
    convolution, cut at N - 1 after each step, which leaves those entries
    exact, as every term is non-negative. In `Decimal`s in the active
    decimal context where the distributions hold them, otherwise in
    doubles, where zeros at the end of a distribution (entries below the
    double range) are dropped first, which changes no sum."""
    if isinstance(distributions[0][0], Decimal):
        arrays = [np.asarray(distribution, dtype=object) for distribution in distributions]
        total = arrays[0][:number_of_systems]
        for array in arrays[1:]:
            # only the entries kept: half the pairs of a full convolution, each a Decimal product
            reversed_, length = array[::-1], len(array)
            entries = []
            for k in range(min(number_of_systems, len(total) + length - 1)):
                # sum_i total[i] array[k - i] over i = low..high, array[k - i] = reversed_[length - 1 - k + i]
                low, high = max(k - length + 1, 0), min(k, len(total) - 1)
                entries.append(np.dot(total[low : high + 1], reversed_[length - 1 - k + low : length - k + high]))
            total = np.array(entries, dtype=object)
        return total
    arrays = [np.asarray(distribution, dtype=float) for distribution in distributions]
    arrays = [np.trim_zeros(array, "b") if array.any() else array[:1] for array in arrays]
    total = arrays[0][:number_of_systems]
    for array in arrays[1:]:
        total = np.convolve(total, array)[:number_of_systems]
    return total


def fleet_systems_down(
    tables: Mapping[str, pd.DataFrame], stock: pd.DataFrame, number_of_systems: int
) -> list:
    """E[min(B, N)] for each row of `stock`, B the backorders at every
    site added up, each site's (X_j - s_j)+ from its backorder table in
    `tables` at its stock s_j (column `stock_level_<name>`), the sites
    taken as independent (`total_backorder_distribution`). Every table
    needs rows up to its largest stock + N - 1. In the tables' arithmetic,
    in the active decimal context for `Decimal`s."""
    columns = {name: (table["p"].to_numpy(), table["shortage_prob"].to_numpy()) for name, table in tables.items()}
    levels = stock[[f"stock_level_{name}" for name in tables]].to_numpy()
    down = []
    for row in levels:
        distributions = [
            backorder_distribution(p, shortage_prob, int(level), number_of_systems)
            for (p, shortage_prob), level in zip(columns.values(), row, strict=True)
        ]
        down.append(expected_min(total_backorder_distribution(distributions, number_of_systems), number_of_systems))
    return down


def expected_min(distribution: Sequence, number_of_systems: int) -> object:
    """E[min(B, N)] from P(B = k) for k = 0..N-1 (or fewer, the rest zero):
    sum_k k P(B = k) + N P(B >= N), with P(B >= N) the mass left over. In
    `Decimal`s in the active decimal context where the distribution holds
    them, otherwise in doubles, each sum correctly rounded (`math.fsum`), so
    that the mass left over is not lost to the rounding of N terms."""
    if isinstance(distribution[0], Decimal):
        below = sum((k * value for k, value in enumerate(distribution)), Decimal(0))
        return below + number_of_systems * (1 - sum(distribution, Decimal(0)))
    values = np.asarray(distribution, dtype=float)
    below = math.fsum(np.arange(len(values)) * values)
    return below + number_of_systems * (1 - math.fsum(values))


# In the unit of Model 1's `work` (a row of its recursion in doubles), in
# doubles and in decimals: `fleet_systems_down`'s work for one row, more for
# each site (its distribution and convolution call) and for each entry of a
# distribution (`expected_min`'s sums), and for each pair of entries convolved
FLEET_ROW_WORK = {False: 20.0, True: 40.0}
FLEET_SITE_WORK = {False: 10.0, True: 20.0}
FLEET_ENTRY_WORK = {False: 1.0, True: 2.0}
CONVOLUTION_PAIR_WORK = {False: 0.001, True: 0.2}


def fleet_systems_down_work(sites: int, number_of_systems: int, *, in_decimal: bool) -> float:
    """An upper bound on the work of `fleet_systems_down` for one row: each
    site's distribution of N entries, and the convolution of each after
    the first with the total so far, at most N x N pairs. Infinite, never
    an `OverflowError`, for an N beyond the range of a float."""
    fleet = float(number_of_systems) if number_of_systems <= sys.float_info.max else math.inf
    work = FLEET_ROW_WORK[in_decimal] + sites * (FLEET_SITE_WORK[in_decimal] + fleet * FLEET_ENTRY_WORK[in_decimal])
    if sites > 1:
        work += (sites - 1) * fleet * fleet * CONVOLUTION_PAIR_WORK[in_decimal]
    return work


def availability_findings(table: pd.DataFrame, number_of_systems: int) -> list[str]:
    """Where `table`'s `availability` (`share_up_availability`) is not what
    it has to be: in [0, 1], and not below `1 - expected_backorders /
    number_of_systems` (E[min(B, N)] is at most E[B]) beyond rounding of
    `ROUNDING_ULPS` units in the last place of 1. A finding per kind, one
    sentence each; none without the column."""
    if "availability" not in table.columns:
        return []
    findings = out_of_range(table, {"availability": (0.0, 1.0)})
    availability = table["availability"].astype(float)
    bound = 1 - table["expected_backorders"].astype(float) / number_of_systems
    below = availability < bound - ROUNDING_ULPS * sys.float_info.epsilon
    if below.any():
        gap = (bound - availability)[below]
        findings.append(
            f"availability is below 1 - expected_backorders / number_of_systems in {int(below.sum())} of "
            f"{len(table)} rows, the first at {table.index.name or 'row'} {below.idxmax()}, by at most "
            f"{float(gap.max()):.3g}, although the systems down are at most the backorders."
        )
    return findings


def in_range_check(table: pd.DataFrame, item: str) -> Check:
    """The `info` postcheck saying that no value is out of its valid range,
    leaving out `availability` when `below_zero_checks` reports it."""
    if "availability" in table.columns and (table["availability"].astype(float) < 0).any():
        return Check("postcheck", item, "Every value but availability is within its valid range.", "", "info")
    return Check("postcheck", item, "Every value is within its valid range.", "", "info")


def below_zero_checks(table: pd.DataFrame, item: str) -> list[Check]:
    """A `warning` when `single_lru_availability` (Model 6's column) is below
    zero somewhere in `table`: more expected backorders than systems. A
    `share_up_availability` column never is (`availability_findings`)."""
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
