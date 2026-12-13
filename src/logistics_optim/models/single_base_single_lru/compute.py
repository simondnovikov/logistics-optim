"""Model 1 backorder recursion, purchase plan, and target lookups.

Reference: Svanberg, Section 1,
equations (1.3)-(1.23).
"""

from __future__ import annotations

import math
import sys
from decimal import MAX_EMAX, MIN_EMIN, ROUND_HALF_EVEN, Context, Decimal, localcontext
from typing import Any

import pandas as pd

from ...availability import (
    availability_findings,
    expected_backorders_beyond,
    in_range_check,
    insert_availability,
    share_up_availability,
    systems_down_from_backorders,
)
from ...checks import Check, out_of_range
from .schema import SingleBaseSingleLRUInput

# Decimal digits the recursion is run in at raised precision.
DECIMAL_DIGITS = 50

# arrival_rate * mean_repair_time above which the recursion runs at raised
# precision, with a margin below the ~708 where doubles stop representing
# its starting value exp(-arrival_rate * mean_repair_time)
RAISED_PRECISION_ABOVE = 500.0

_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "p": (0.0, 1.0),
    "shortage_prob": (0.0, 1.0),
    "fill_rate": (0.0, 1.0),
    "expected_backorders": (0.0, None),
    "backorder_variance": (0.0, None),
}


def _recursion(lam_t: Any, p_0: Any, s_max: int) -> tuple[list, list, list, list]:
    """p, R, EBO and VBO for s = 0..s_max by recursions (1.5), (1.7), (1.11)
    and (1.18), in the arithmetic of its arguments (float or Decimal)."""
    # allocated whole: a size no machine has the address space for fails here,
    # not after hours of filling
    p = [p_0] * (s_max + 1)
    r = [1 - p_0] * (s_max + 1)
    ebo = [lam_t] * (s_max + 1)
    vbo = [lam_t] * (s_max + 1)
    for s in range(s_max):
        p[s + 1] = lam_t * p[s] / (s + 1)
        r[s + 1] = r[s] - p[s + 1]
        ebo[s + 1] = ebo[s] - r[s]
        vbo[s + 1] = vbo[s] - (ebo[s] + ebo[s + 1]) * (1 - r[s])
    return p, r, ebo, vbo


def _starts_in_doubles(lam_t: float) -> bool:
    # below the smallest normal double every p(s) would be 0 or imprecise,
    # leaving shortage_prob at 1 and expected_backorders falling below zero
    return math.exp(-lam_t) >= sys.float_info.min


def decimal_context() -> Context:
    # every setting given: what is left out is copied from decimal.DefaultContext,
    # which the host application may have changed
    return Context(
        prec=DECIMAL_DIGITS, rounding=ROUND_HALF_EVEN, Emin=MIN_EMIN, Emax=MAX_EMAX, capitals=1, clamp=0, flags=[], traps=[]
    )


def check_computable(params: SingleBaseSingleLRUInput) -> None:
    """`ValueError` if no table can be computed for this input: the
    recursion's starting value is not representable in either arithmetic."""
    lam_t = params.arrival_rate * params.mean_repair_time
    context = decimal_context()
    if not _starts_in_doubles(lam_t) and not Decimal(-lam_t).exp(context).is_normal(context):
        raise ValueError(
            f"{params.item_name}: arrival_rate * mean_repair_time = {lam_t:g} is beyond "
            "the range of this recursion, which starts from "
            f"exp(-arrival_rate * mean_repair_time), even in {DECIMAL_DIGITS}-digit arithmetic"
        )


def raised_precision_needed(params: SingleBaseSingleLRUInput, *, raised_precision: bool = False) -> bool:
    """Whether `backorder_table` runs in `DECIMAL_DIGITS`-digit arithmetic."""
    return raised_precision or params.arrival_rate * params.mean_repair_time > RAISED_PRECISION_ABOVE


def precompute(
    raw: object, params: SingleBaseSingleLRUInput, *, raised_precision: bool = False, decimal_values: bool = False
) -> list[Check]:
    """How this input's table will be computed, as a record. `ValueError` if
    it cannot be computed at all (`check_computable`). `decimal_values`: the
    caller keeps the table as `Decimal` (`backorder_table`'s keyword)."""
    check_computable(params)
    # the raw input's paths are recorded first; a caller holding only the final input has none
    paths = raw.path_checks() if hasattr(raw, "path_checks") else []
    return paths + _precision_checks(params, raised_precision=raised_precision, decimal_values=decimal_values)


def _precision_checks(
    params: SingleBaseSingleLRUInput, *, raised_precision: bool, decimal_values: bool
) -> list[Check]:
    lam_t = params.arrival_rate * params.mean_repair_time
    kept = "kept in it." if decimal_values else "rounded to doubles."
    in_decimal = f"recursion is run in {DECIMAL_DIGITS}-digit decimal arithmetic and its results {kept}"
    if lam_t > RAISED_PRECISION_ABOVE:
        return [
            Check(
                "precompute",
                params.item_name,
                f"arrival_rate * mean_repair_time = {lam_t:g} is above {RAISED_PRECISION_ABOVE:g}. The recursion "
                f"starts from exp(-{lam_t:g}): double precision cannot represent that beyond about 708, and "
                "below that its rounding residue grows with the product.",
                f"The same {in_decimal}",
                "warning",
            )
        ]
    if raised_precision:
        return [
            Check(
                "precompute",
                params.item_name,
                "Raised precision was requested.",
                f"The {in_decimal}",
                "info",
            )
        ]
    return [
        Check(
            "precompute",
            params.item_name,
            f"arrival_rate * mean_repair_time = {lam_t:g} is at most {RAISED_PRECISION_ABOVE:g}.",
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
# double precision. A row in `DECIMAL_DIGITS`-digit arithmetic, and building
# the table around the rows, in that unit, measured on one machine:
DECIMAL_ROW_WORK = 5.0
TABLE_WORK = 250.0
# and, in doubles and in decimals, a row's availability from the systems down,
# and a stock level the recursion is continued past the table for them
AVAILABILITY_ROW_WORK = {False: 0.5, True: 2.0}
CONTINUED_ROW_WORK = {False: 0.25, True: 1.0}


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
    return TABLE_WORK + rows * (DECIMAL_ROW_WORK if in_decimal else 1.0)


def work(params: SingleBaseSingleLRUInput, *, raised_precision: bool = False) -> float:
    """An estimate of the elementary steps `backorder_table(params,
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

    The recursion starts from exp(-lambda*T). Above
    `RAISED_PRECISION_ABOVE`, or with `raised_precision`, it is run in
    `DECIMAL_DIGITS`-digit arithmetic and the results are rounded to doubles
    (`precompute` records which); `decimal_values` keeps them as `Decimal`
    instead. Where the starting value is not representable even then,
    `ValueError` (`check_computable`).

    With `number_of_systems` N, the recursion runs on N stock levels past
    `max_stock_level`, keeping only the EBO it needs
    (`expected_backorders_beyond`), and `availability`, after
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
            p, r, ebo, vbo = _recursion(lam_t, (-lam_t).exp(), s_max)
        else:
            p, r, ebo, vbo = _recursion(lam_t, math.exp(-lam_t), s_max)
        fill = [1 - x for x in r]
        columns = [p, r, fill, ebo, vbo]
        if fleet:
            # (1.5) continued past the table, for EBO(s + N)
            beyond = expected_backorders_beyond(lambda k, p_k: lam_t * p_k / (k + 1), p[-1], r[-1], ebo[-1], s_max, fleet)
            down = systems_down_from_backorders(ebo, beyond, fleet)
            columns.append(list(share_up_availability(pd.Series(down), fleet)))
    if isinstance(p[0], Decimal) and not decimal_values:
        columns = [[float(value) for value in column] for column in columns]
    return _table(params, *columns)


def _table(
    params: SingleBaseSingleLRUInput, p: list, r: list, fill: list, ebo: list, vbo: list, availability: list | None = None
) -> pd.DataFrame:
    s_max = params.max_stock_level
    stock_level = pd.RangeIndex(s_max + 1, name="stock_level")
    table = pd.DataFrame(
        {
            "item": params.item_name,
            "p": p,
            "shortage_prob": r,
            "fill_rate": fill,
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
