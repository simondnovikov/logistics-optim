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
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from decimal import Decimal
from typing import Any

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
    probabilities: Iterable, r: object, ebo: object, stock: int, number_of_systems: int
) -> list:
    """EBO at stock levels max(stock + 1, N)..stock + N, continuing a
    backorder table's recursions from its last row, `stock`, with that
    row's P(X > stock) `r` and EBO `ebo`: `probabilities` gives P(X = k)
    for k = stock + 1..stock + N, one at a time (`stepped`, or for a
    Poisson pipeline `logistics_optim.poisson.poisson_probabilities_beyond`),
    and R and EBO follow as in Model 1's recursions. Only the levels
    `systems_down_from_backorders` reads are kept, so memory does not grow
    with N. In the arithmetic of the values (in the active decimal context
    for `Decimal`s)."""
    keep_from = max(stock + 1, number_of_systems)
    kept = []
    for k, p in zip(range(stock, stock + number_of_systems), probabilities, strict=False):
        ebo, r = ebo - r, r - p
        if k + 1 >= keep_from:
            kept.append(ebo)
    if len(kept) != stock + number_of_systems - keep_from + 1:
        raise ValueError(f"expected_backorders_beyond: fewer than {number_of_systems} probabilities")
    return kept


def stepped(next_p: Callable[[int, object], object], p: object, stock: int, count: int) -> Iterator:
    """P(X = k) for k = stock + 1..stock + count, one at a time, from P(X =
    stock) `p` by a table's own step, `next_p(k, P(X = k))` giving P(X =
    k + 1)."""
    for k in range(stock, stock + count):
        p = next_p(k, p)
        yield p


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


def continued_probabilities(p: Sequence, next_p: Callable[[int, object], object], length: int) -> list:
    """P(X = k) for k = 0..length-1: a backorder table's `p` column, and past
    its last row the table's own step, `next_p(k, P(X = k))` giving
    P(X = k + 1). In the arithmetic of the values (in the active decimal
    context for `Decimal`s)."""
    values = list(p[:length])
    for k in range(len(values) - 1, length - 1):
        values.append(next_p(k, values[k]))
    return values


def fleet_systems_down(
    tables: Mapping[str, pd.DataFrame],
    stock: pd.DataFrame,
    number_of_systems: int,
    steps: Mapping[str, Callable[[int, object], object]],
) -> list:
    """E[min(B, N)] for each row of `stock`, B the backorders at every
    site added up, each site's (X_j - s_j)+ from its backorder table in
    `tables` at its stock s_j (column `stock_level_<name>`), the sites
    taken as independent (`total_backorder_distribution`). A table need
    not be longer than the largest stock read from it: past its last row
    it is continued by its pipeline's step in `steps` (`next_p(k, P(X =
    k))`, giving P(X = k + 1)). With one site this is EBO(s) - EBO(s + N)
    (`systems_down_from_backorders`), continued N levels past the table
    keeping only the values read (`expected_backorders_beyond`), so memory
    does not grow with N. With several, each site's P(X = k) is continued
    to its largest stock + N - 1 for the convolution, a value per level and
    no table rows. In the tables' arithmetic, in the active decimal context
    for `Decimal`s."""
    levels = stock[[f"stock_level_{name}" for name in tables]].to_numpy()
    if len(tables) == 1:
        ((name, table),) = tables.items()
        last = table.iloc[-1]
        top = len(table) - 1
        beyond = expected_backorders_beyond(
            stepped(steps[name], last["p"], top, number_of_systems),
            last["shortage_prob"],
            last["expected_backorders"],
            top,
            number_of_systems,
        )
        down = systems_down_from_backorders(table["expected_backorders"].tolist(), beyond, number_of_systems)
        return [down[int(level)] for level in levels[:, 0]]
    columns = {}
    for (name, table), top in zip(tables.items(), levels.max(axis=0), strict=True):
        p = continued_probabilities(table["p"].tolist(), steps[name], int(top) + number_of_systems)
        dtype = object if isinstance(p[0], Decimal) else float
        columns[name] = (np.asarray(p, dtype=dtype), table["shortage_prob"].to_numpy())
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


def pooled_units_checks(item: str, quantity_per_system: int, number_of_systems: int | None) -> list[Check]:
    """A `warning` when `item` has several units on each system and the
    table has an availability column (Models 1 to 6): the units are pooled
    into one item, and the model's availability takes every missing unit to
    hold down a system of its own."""
    if quantity_per_system == 1 or number_of_systems is None:
        return []
    return [
        Check(
            "precompute",
            item,
            f"quantity_per_system is {quantity_per_system}: each system carries {quantity_per_system} units of "
            "this item, and the model takes all of them as one pooled item. Its rate columns are read as the "
            "item's removals over all its installed units together, not per installed unit.",
            "It is run as it is. Its availability takes every missing unit of an item to hold down a system of its "
            "own, so it is not the share of systems with all their units installed.",
            "warning",
        )
    ]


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
