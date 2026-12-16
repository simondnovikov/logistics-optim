"""Model 1 backorder recursion, purchase plan, and target lookups.

Reference: Svanberg, Section 1,
equations (1.3)-(1.23).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from decimal import Decimal, localcontext
from typing import Any

import numpy as np
import pandas as pd

from ...availability import (
    availability_findings,
    expected_backorders_beyond,
    in_range_check,
    insert_availability,
    pooled_units_checks,
    share_up_availability,
    systems_down_from_backorders,
)
from ...checks import Check, out_of_range
from ...poisson import decimal_log_poisson, log_poisson, poisson_probabilities_beyond
from ...precision import DECIMAL_DIGITS, decimal_context
from .schema import SingleBaseSingleLRUInput

_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "p": (0.0, 1.0),
    "shortage_prob": (0.0, 1.0),
    "no_shortage_prob": (0.0, 1.0),
    "expected_backorders": (0.0, None),
    "backorder_variance": (0.0, None),
}


def _recursion(lam_t: Any, p: list) -> tuple[list, list, list]:
    """R, EBO and VBO for s = 0..len(p)-1 by recursions (1.7), (1.11) and
    (1.18) from P(X = s), `p`, in the arithmetic of its arguments (float or
    Decimal)."""
    s_max = len(p) - 1
    r = [1 - p[0]] * (s_max + 1)
    ebo = [lam_t] * (s_max + 1)
    vbo = [lam_t] * (s_max + 1)
    for s in range(s_max):
        r[s + 1] = r[s] - p[s + 1]
        ebo[s + 1] = ebo[s] - r[s]
        vbo[s + 1] = vbo[s] - (ebo[s] + ebo[s + 1]) * (1 - r[s])
    return r, ebo, vbo


def log_probabilities(lam_t: Any, s_max: int) -> Any:
    """log P(X = s) for s = 0..s_max, X Poisson with mean `lam_t`
    (`logistics_optim.poisson`): for a `Decimal` mean, a list of `Decimal`s
    by the logarithm of recursion (1.5); otherwise an array of doubles, the
    logarithm of (1.3) itself, which keeps its relative precision where the
    recursion's running sum of logarithms would not."""
    if isinstance(lam_t, Decimal):
        return decimal_log_poisson(lam_t, s_max + 1)
    return log_poisson(lam_t, 0, s_max + 1)


def poisson_step(mean: Any) -> Callable[[int, Any], Any]:
    """(1.5) as a step, P(X = k + 1) from k and P(X = k), for a Poisson
    pipeline with this mean, in the arithmetic of `mean`. Model 1's own
    table carries these probabilities as logarithms instead
    (`log_probabilities`)."""
    return lambda k, p_k: mean * p_k / (k + 1)


# The recursions subtract a shortage probability, at most 1, from expected
# backorders of about the product, which a double resolves only below 2^53,
# and `DECIMAL_DIGITS` digits up to 10^(DECIMAL_DIGITS - 1). Past about 2.3e18
# every probability of a table that fits in memory is 0 in decimals, so the
# shortage probabilities subtracted are exactly 1.
DOUBLES_RESOLVE_BELOW = 2.0**53
DECIMALS_RESOLVE_UP_TO = 10.0 ** (DECIMAL_DIGITS - 1)


def check_computable(params: SingleBaseSingleLRUInput) -> None:
    """`ValueError` if no table can be computed for this input: above a
    product arrival_rate * mean_repair_time of `DECIMALS_RESOLVE_UP_TO`,
    where even `DECIMAL_DIGITS`-digit arithmetic no longer resolves the
    recursions' subtractions (or where the product overflows a double).
    The probabilities themselves are representable at any product: the
    recursion starts from log P(X = 0) = -arrival_rate * mean_repair_time,
    not from its exponential."""
    lam_t = params.arrival_rate * params.mean_repair_time
    if not lam_t <= DECIMALS_RESOLVE_UP_TO:
        raise ValueError(
            # every digit a double has, so that a product just above the limit does not print as it
            f"{params.item_name}: arrival_rate * mean_repair_time = {lam_t!r} is above "
            f"{DECIMALS_RESOLVE_UP_TO:g}, where even {DECIMAL_DIGITS}-digit arithmetic cannot subtract a shortage "
            "probability of 1 from expected backorders of that size"
        )


def raised_precision_needed(params: SingleBaseSingleLRUInput, *, raised_precision: bool = False) -> bool:
    """Whether `backorder_table` runs in `DECIMAL_DIGITS`-digit arithmetic:
    when asked, or from a product of `DOUBLES_RESOLVE_BELOW` (2^53) on,
    where a double cannot subtract a shortage probability from expected
    backorders that large. Below it doubles hold every probability, as a
    logarithm."""
    return raised_precision or params.arrival_rate * params.mean_repair_time >= DOUBLES_RESOLVE_BELOW


def precompute(
    raw: object, params: SingleBaseSingleLRUInput, *, raised_precision: bool = False, decimal_values: bool = False
) -> list[Check]:
    """How this input's table will be computed, as a record. `ValueError` if
    it cannot be computed at all (`check_computable`). `decimal_values`: the
    caller keeps the table as `Decimal` (`backorder_table`'s keyword)."""
    check_computable(params)
    # the raw input's paths are recorded first; a caller holding only the final input has none
    paths = raw.path_checks() if hasattr(raw, "path_checks") else []
    pooled = pooled_units_checks(params.item_name, getattr(raw, "quantity_per_system", 1), params.number_of_systems)
    return [
        *paths,
        *pooled,
        *_precision_checks(params, raised_precision=raised_precision, decimal_values=decimal_values),
    ]


def _precision_checks(
    params: SingleBaseSingleLRUInput, *, raised_precision: bool, decimal_values: bool
) -> list[Check]:
    kept = "kept in it." if decimal_values else "rounded to doubles."
    lam_t = params.arrival_rate * params.mean_repair_time
    if lam_t >= DOUBLES_RESOLVE_BELOW:
        return [
            Check(
                "precompute",
                params.item_name,
                f"arrival_rate * mean_repair_time = {lam_t:g} is at least 2^53 (about "
                f"{DOUBLES_RESOLVE_BELOW:.2g}). A double cannot subtract a shortage probability, at most 1, from "
                "expected backorders that large, so in doubles the recursion would leave them unchanged from row "
                "to row.",
                f"The recursion is run in {DECIMAL_DIGITS}-digit decimal arithmetic and its results {kept}",
                "warning",
            )
        ]
    if raised_precision:
        return [
            Check(
                "precompute",
                params.item_name,
                "Raised precision was requested.",
                f"The recursion is run in {DECIMAL_DIGITS}-digit decimal arithmetic and its results {kept}",
                "info",
            )
        ]
    return [
        Check(
            "precompute",
            params.item_name,
            f"arrival_rate * mean_repair_time is {lam_t:g}, below 2^53; the recursion's probabilities are carried "
            "as logarithms, which double precision represents at any product.",
            "The recursion is run in double precision.",
            "info",
        )
    ]


def default_max_stock_level(lam_t: float) -> int:
    """The horizon `resolve()` picks when none is given: ten standard
    deviations above the mean, plus ten."""
    return math.ceil(lam_t + 10 * math.sqrt(lam_t) + 10)


def postcheck(
    params: SingleBaseSingleLRUInput, table: pd.DataFrame, *, raised_precision: bool = False
) -> list[Check]:
    """What the computed table shows that its reader has to know: values
    outside their valid range, `availability` among them
    (`availability_findings`), with what would remove them."""
    findings = out_of_range(table, _BOUNDS)
    if params.number_of_systems:
        findings += availability_findings(table, params.number_of_systems)
    if not findings:
        return [in_range_check(table, params.item_name)]
    lam_t = params.arrival_rate * params.mean_repair_time
    beyond = f"read entries beyond stock level {default_max_stock_level(lam_t)} as zero, or lower max_stock_level"
    if raised_precision_needed(params, raised_precision=raised_precision):
        decision = (
            "These entries lie below what the recursion resolves even in "
            f"{DECIMAL_DIGITS}-digit arithmetic, far beyond the mean; {beyond}."
        )
        return [Check("postcheck", params.item_name, finding, decision, "warning") for finding in findings]
    if params.max_stock_level > default_max_stock_level(lam_t):
        decision = (
            "This is rounding residue of the recursion. Computing this model at raised precision "
            f"({DECIMAL_DIGITS} digits) removes it up to stock level {default_max_stock_level(lam_t)}; {beyond}."
        )
    else:
        decision = (
            "This is rounding residue of double-precision arithmetic at stock levels where the true value is "
            f"close to its bound. Computing this model at raised precision ({DECIMAL_DIGITS} digits) removes it."
        )
    return [Check("postcheck", params.item_name, finding, decision, "warning", True) for finding in findings]


def table_rows(params: SingleBaseSingleLRUInput, *, raised_precision: bool = False) -> int:
    """Rows `backorder_table` will have, known without computing it."""
    return params.max_stock_level + 1


# The unit of every model's `work` estimate is one row of this recursion in
# double precision. A row of a recursion in `DECIMAL_DIGITS`-digit
# arithmetic (the other models' own), a row of this table in it, whose
# probability is exponentiated from its logarithm (a 50-digit exp takes from
# about 15 microseconds at a logarithm of -5 to 35 at -1e18), and building the
# table around the rows, in that unit, measured on one machine:
DECIMAL_ROW_WORK = 5.0
DECIMAL_TABLE_ROW_WORK = 27.0
TABLE_WORK = 250.0
# and, in doubles and in decimals, a row's availability from the systems down,
# and a stock level the recursion is continued past the table for them, its
# probability exponentiated from its logarithm too
AVAILABILITY_ROW_WORK = {False: 0.5, True: 2.0}
CONTINUED_ROW_WORK = {False: 0.25, True: 27.0}


def as_work(count: int) -> float:
    """`count` as a float, infinite beyond the range of one, so that an
    estimate of work never raises on an input too large to compute."""
    return float(count) if count <= sys.float_info.max else math.inf


def finite_or_inf(work: float) -> float:
    """`work`, infinite where its arithmetic made it NaN (an infinity less
    another), so that a caller comparing it with a bound declines it."""
    return math.inf if math.isnan(work) else work


def table_work(rows: float, *, in_decimal: bool) -> float:
    """The work of one `backorder_table` of `rows` rows."""
    return TABLE_WORK + rows * (DECIMAL_TABLE_ROW_WORK if in_decimal else 1.0)


def work(params: SingleBaseSingleLRUInput, *, raised_precision: bool = False) -> float:
    """An upper bound, up to the constants measured for it, on the
    elementary steps `backorder_table(params,
    raised_precision=raised_precision)` takes, known without running it:
    its rows, each in the arithmetic it is run in, and with
    `number_of_systems` N the recursion continued N stock levels
    (`CONTINUED_ROW_WORK`) and each row's availability
    (`AVAILABILITY_ROW_WORK`)."""
    in_decimal = raised_precision_needed(params, raised_precision=raised_precision)
    rows = as_work(table_rows(params))
    if not params.number_of_systems:
        return finite_or_inf(table_work(rows, in_decimal=in_decimal))
    continued = as_work(params.number_of_systems) * CONTINUED_ROW_WORK[in_decimal]
    return finite_or_inf(table_work(rows, in_decimal=in_decimal) + continued + rows * AVAILABILITY_ROW_WORK[in_decimal])


def backorder_table(
    params: SingleBaseSingleLRUInput, *, raised_precision: bool = False, decimal_values: bool = False
) -> pd.DataFrame:
    """Backorder/purchase table for stock levels s = 0..max_stock_level.

    Row s is the state after s units are owned; buying the s-th unit is what
    moves the system from row s-1 to row s, so rows s >= 1 double as the
    purchase order (this is the single-item degenerate case of the general
    "which item to buy next" sequence later models will produce).

    P(X = s), (1.3), is carried as its logarithm, log P(X = 0) = -lambda*T
    (`log_probabilities`), and exponentiated once, for the `p` column; R, EBO and VBO follow from it by (1.7), (1.11) and (1.18). In
    doubles, or with `raised_precision` or from a product of
    `DOUBLES_RESOLVE_BELOW` on in `DECIMAL_DIGITS`-digit arithmetic, the
    results rounded to doubles (`precompute` records which);
    `decimal_values` keeps them as `Decimal` instead. `ValueError` above a
    product of `DECIMALS_RESOLVE_UP_TO` (`check_computable`).

    With `number_of_systems` N, the recursion runs on N stock levels past
    `max_stock_level`, from the same logarithms, keeping only the EBO it
    needs (`expected_backorders_beyond`), and `availability`, after
    `expected_backorders`, is the expected share of systems up,
    1 - (EBO(s) - EBO(s + N)) / N (`share_up_availability` of
    `systems_down_from_backorders`), in the recursion's arithmetic.
    """
    check_computable(params)
    lam_t = params.arrival_rate * params.mean_repair_time
    fleet = params.number_of_systems
    s_max = params.max_stock_level

    with localcontext(decimal_context()):
        if raised_precision_needed(params, raised_precision=raised_precision):
            lam_t = Decimal(lam_t)
            log_p = log_probabilities(lam_t, s_max)
            p = [value.exp() for value in log_p]
        else:
            log_p = log_probabilities(lam_t, s_max)
            p = np.exp(log_p).tolist()
        r, ebo, vbo = _recursion(lam_t, p)
        no_shortage = [1 - x for x in r]
        columns = [p, r, no_shortage, ebo, vbo]
        if fleet:
            # (1.5) continued past the table from its logarithms, for EBO(s + N)
            probabilities = poisson_probabilities_beyond(lam_t, log_p[-1], s_max, fleet)
            beyond = expected_backorders_beyond(probabilities, r[-1], ebo[-1], s_max, fleet)
            down = systems_down_from_backorders(ebo, beyond, fleet)
            columns.append(list(share_up_availability(pd.Series(down), fleet)))
    if isinstance(p[0], Decimal) and not decimal_values:
        columns = [[float(value) for value in column] for column in columns]
    return _table(params, *columns)


def _table(
    params: SingleBaseSingleLRUInput, p: list, r: list, no_shortage: list, ebo: list, vbo: list, availability: list | None = None
) -> pd.DataFrame:
    s_max = params.max_stock_level
    stock_level = pd.RangeIndex(s_max + 1, name="stock_level")
    table = pd.DataFrame(
        {
            "item": params.item_name,
            "p": p,
            "shortage_prob": r,
            "no_shortage_prob": no_shortage,
            "expected_backorders": ebo,
            "backorder_variance": vbo,
            "unit_cost": params.unit_cost,
            "cumulative_cost": [params.unit_cost * s for s in stock_level],
        },
        index=stock_level,
    )
    if availability is None:
        return table
    return insert_availability(table, pd.Series(availability, index=stock_level, name="availability"))


def optimal_stock_level(table: pd.DataFrame, backorder_cost: float) -> int:
    """Smallest s minimizing q*EBO(s) + cumulative_cost(s) (Proposition 1.1).

    `backorder_cost` is q, the cost per grounded aircraft.
    """
    if backorder_cost <= 0:
        raise ValueError("backorder_cost (q) must be positive")
    unit_cost = table["unit_cost"].iloc[0]
    threshold = unit_cost / backorder_cost
    matches = table.index[table["shortage_prob"] <= threshold]
    if len(matches) == 0:
        raise ValueError(
            "no stock level in the tabulated range satisfies R(s) <= c/q; "
            "increase max_stock_level"
        )
    return int(matches[0])


def basket_for_target(
    table: pd.DataFrame,
    *,
    target_ebo: float | None = None,
    budget: float | None = None,
) -> pd.Series:
    """Basket (table row) meeting a target expected-backorder level and/or budget.

    With `target_ebo`, returns the cheapest basket achieving EBO(s) <=
    target_ebo (optionally capped by `budget`). With only `budget`, returns
    the best basket affordable within it.
    """
    if target_ebo is None and budget is None:
        raise ValueError("provide target_ebo and/or budget")

    candidates = table
    if target_ebo is not None:
        candidates = candidates[candidates["expected_backorders"] <= target_ebo]
    if budget is not None:
        candidates = candidates[candidates["cumulative_cost"] <= budget]

    if candidates.empty:
        raise ValueError("no stock level in the tabulated range satisfies the target(s)")

    return candidates.iloc[0] if target_ebo is not None else candidates.iloc[-1]


def basket_for_availability_targets(table: pd.DataFrame, availability_targets: list[float]) -> pd.DataFrame:
    """A basket for each of several availability targets (e.g. [0.8, 0.9,
    0.95]), one row per target: the first row of `table` whose
    `availability` column is at least the target, and that column's value
    as `achieved_availability`. Organizations typically think in these
    terms rather than in absolute EBO, so this is the usual entry point for
    target-driven basket selection.

    The column is each model's own (`number_of_systems` has to be given for
    the table to have one); this function works on any table with an
    `availability` column whose rows are in order of cost. The first row
    reaching a target is the cheapest basket only among the table's rows:
    here every stock level, but in Model 2 the steps of an allocation made
    by another measure (total expected backorders), where a stock off that
    path can reach the target for less.
    """
    if "availability" not in table.columns:
        raise ValueError("the table has no availability column: its input gave no number_of_systems")
    if not availability_targets:
        raise ValueError("provide at least one availability target")

    records = []
    for availability in availability_targets:
        if not 0 < availability < 1:
            raise ValueError(f"availability target {availability!r} must be in (0, 1)")
        candidates = table[table["availability"] >= availability]
        if candidates.empty:
            raise ValueError(f"no row of the table reaches an availability of {availability!r}")
        row = candidates.iloc[0]
        record = row.to_dict()
        record["availability_target"] = availability
        record["achieved_availability"] = row["availability"]
        record["stock_level"] = int(row.name)
        records.append(record)

    return pd.DataFrame.from_records(records).set_index("availability_target")
