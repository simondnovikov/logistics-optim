"""Model 1 backorder recursion, purchase plan, and target lookups.

Reference: Svanberg, Section 1,
equations (1.3)-(1.23).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Iterable, Sequence
from decimal import Decimal, localcontext
from typing import Any

import numpy as np
import pandas as pd

from ...availability import (
    availability_findings,
    expected_backorders_beyond,
    in_range_check,
    pooled_units_checks,
    share_up_availability,
    systems_down_from_backorders,
)
from ...checks import Check, out_of_range
from ...pipeline_start import ItemStart, PipelineStart, start_checks, starting_stocks
from ...poisson import decimal_log_poisson, log_poisson, poisson_probabilities_beyond
from ...precision import DECIMAL_DIGITS, DECIMALS_RESOLVE_UP_TO, decimal_context
from ...tails import poisson_backorder_moments, poisson_levels_read, share_up
from .schema import SingleBaseSingleLRUInput

_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "p": (0.0, 1.0),
    "backorder_prob": (0.0, 1.0),
    "no_backorder_prob": (0.0, 1.0),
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


def check_finite_product(name: str, lam_t: float) -> None:
    """`ValueError`, naming the item, if its demand_rate * repair_turnaround_time is not a finite double."""
    if not math.isfinite(lam_t):
        raise ValueError(f"{name}: demand_rate * repair_turnaround_time = {lam_t!r} is not a finite number")


def check_computable(params: SingleBaseSingleLRUInput, *, raised_precision: bool = False) -> None:
    """`ValueError` if no table can be computed for this input: a product
    demand_rate * repair_turnaround_time that is not a finite double, or, with
    `raised_precision`, one above `DECIMALS_RESOLVE_UP_TO`, where
    `DECIMAL_DIGITS`-digit arithmetic no longer resolves the recursions'
    subtractions. In doubles every row is summed from the definitions, so
    any finite product is computed."""
    lam_t = params.demand_rate * params.repair_turnaround_time
    check_finite_product(params.item_name, lam_t)
    if raised_precision and lam_t > DECIMALS_RESOLVE_UP_TO:
        raise ValueError(
            # every digit a double has, so that a product just above the limit does not print as it
            f"{params.item_name}: demand_rate * repair_turnaround_time = {lam_t!r} is above "
            f"{DECIMALS_RESOLVE_UP_TO:g}, where {DECIMAL_DIGITS}-digit arithmetic cannot subtract a backorder "
            "probability of 1 from expected backorders of that size; compute it without raised precision"
        )


def _start(params: SingleBaseSingleLRUInput) -> PipelineStart:
    name = params.item_name
    return starting_stocks(
        [
            ItemStart(
                name,
                on=params.start_at_pipeline_mean,
                means={name: params.demand_rate * params.repair_turnaround_time},
                unit_prices={name: params.unit_price},
                max_stock_level=params.max_stock_level,
            )
        ]
    )


def first_stock_level(params: SingleBaseSingleLRUInput) -> int:
    """The stock level of the table's first row: 0, or with
    `start_at_pipeline_mean` the pipeline's mean, rounded down, where that is
    within `max_stock_level`."""
    if not params.start_at_pipeline_mean:
        return 0
    return _start(params).stocks[params.item_name][params.item_name]


def raised_precision_needed(params: SingleBaseSingleLRUInput, *, raised_precision: bool = False) -> bool:
    """Whether `backorder_table` runs in `DECIMAL_DIGITS`-digit arithmetic:
    only when asked. Doubles compute every row from the definitions, which
    keep their relative precision at any product and any stock level."""
    return raised_precision


def precompute(
    raw: object, params: SingleBaseSingleLRUInput, *, raised_precision: bool = False, decimal_values: bool = False
) -> list[Check]:
    """How this input's table will be computed, as a record. `ValueError` if
    it cannot be computed at all (`check_computable`). `decimal_values`: the
    caller keeps the table as `Decimal` (`backorder_table`'s keyword)."""
    check_computable(params, raised_precision=raised_precision)
    # the raw input's paths are recorded first; a caller holding only the final input has none
    paths = raw.path_checks() if hasattr(raw, "path_checks") else []
    pooled = pooled_units_checks(params.item_name, getattr(raw, "quantity_per_system", 1), params.number_of_systems)
    return [
        *paths,
        *pooled,
        *start_checks(_start(params), params.item_name),
        *_precision_checks(params, raised_precision=raised_precision, decimal_values=decimal_values),
    ]


def _precision_checks(
    params: SingleBaseSingleLRUInput, *, raised_precision: bool, decimal_values: bool
) -> list[Check]:
    kept = "kept in it." if decimal_values else "rounded to doubles."
    lam_t = params.demand_rate * params.repair_turnaround_time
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
            f"demand_rate * repair_turnaround_time is {lam_t:g}; every row's backorder probability, expected backorders "
            "and variance are computed from their definitions, which double precision resolves at any product.",
            "The table is computed in double precision.",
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
    lam_t = params.demand_rate * params.repair_turnaround_time
    beyond = f"read entries beyond stock level {default_max_stock_level(lam_t)} as zero"
    if not _start(params).on:
        beyond += ", or lower max_stock_level"
    if raised_precision_needed(params, raised_precision=raised_precision):
        decision = (
            "These entries lie below what the recursion resolves even in "
            f"{DECIMAL_DIGITS}-digit arithmetic, far beyond the mean. Computed without raised precision, every "
            f"row is summed from its definition and resolves them; or {beyond}."
        )
        return [Check("postcheck", params.item_name, finding, decision, "warning") for finding in findings]
    if params.max_stock_level > default_max_stock_level(lam_t):
        decision = (
            "This is rounding residue of double-precision arithmetic. Up to stock level "
            f"{default_max_stock_level(lam_t)}, computing this model at raised precision ({DECIMAL_DIGITS} digits) "
            f"removes it; beyond it, doubles are the more precise of the two: {beyond}."
        )
    else:
        decision = (
            "This is rounding residue of double-precision arithmetic at stock levels where the true value is "
            f"close to its bound. Computing this model at raised precision ({DECIMAL_DIGITS} digits) removes it."
        )
    return [Check("postcheck", params.item_name, finding, decision, "warning", True) for finding in findings]


def table_rows(params: SingleBaseSingleLRUInput, *, raised_precision: bool = False) -> int:
    """Rows `backorder_table` will have, known without computing it."""
    return params.max_stock_level - first_stock_level(params) + 1


# The unit of every model's `work` estimate is one row of this recursion in
# double precision. A row of this table in `DECIMAL_DIGITS`-digit
# arithmetic, whose probability is exponentiated from its logarithm (a
# 50-digit exp takes from about 15 microseconds at a logarithm of -5 to 35 at
# -1e18), and building the table around the rows, in that unit, measured on
# one machine:
DECIMAL_TABLE_ROW_WORK = 27.0
TABLE_WORK = 250.0
# and, in doubles and in decimals, a row's availability from the systems down,
# and in decimals a stock level the recursion is continued past the table for
# them, its probability exponentiated from its logarithm too
AVAILABILITY_ROW_WORK = {False: 0.5, True: 2.0}
CONTINUED_ROW_WORK = 27.0
# and a stock level of this table in doubles, whose probability and the sums
# over it take about a third of a row of the recursion, and a copy
# of a table for an item of the same pipeline (`backorder_tables`) and each of
# its rows
SUMMED_ROW_WORK = 0.5
TABLE_COPY_WORK = 100.0
COPY_ROW_WORK = 0.1
# and of one read beyond the rows of a table, by a model that counts them apart
LEVEL_BEYOND_WORK = 0.15


def as_work(count: int) -> float:
    """`count` as a float, infinite beyond the range of one, so that an
    estimate of work never raises on an input too large to compute."""
    return float(count) if count <= sys.float_info.max else math.inf


def finite_or_inf(work: float) -> float:
    """`work`, infinite where its arithmetic made it NaN (an infinity less
    another), so that a caller comparing it with a bound declines it."""
    return math.inf if math.isnan(work) else work


def table_work(rows: float, mean: float, *, in_decimal: bool, first: float = 0.0) -> float:
    """The work of one `backorder_table` up to `rows` rows for a pipeline with
    this mean, in doubles those from stock level `first` on, without `number_of_systems`: in doubles the stock levels
    whose probabilities it sums (`logistics_optim.tails.poisson_levels_read`,
    `SUMMED_ROW_WORK`), in decimals its rows."""
    if in_decimal:
        return TABLE_WORK + rows * DECIMAL_TABLE_ROW_WORK
    if not math.isfinite(mean) or rows == math.inf:
        return math.inf
    return TABLE_WORK + poisson_levels_read(mean, first, rows) * SUMMED_ROW_WORK


def work(params: SingleBaseSingleLRUInput, *, raised_precision: bool = False) -> float:
    """An upper bound, up to the constants measured for it, on the
    elementary steps `backorder_table(params,
    raised_precision=raised_precision)` takes, known without running it.

    In doubles: the stock levels whose tail probabilities it sums
    (`logistics_optim.tails.poisson_levels_read`, `SUMMED_ROW_WORK`), its
    rows' and, with `number_of_systems` N, those of the levels N above
    them, and each row's availability (`AVAILABILITY_ROW_WORK`). In
    decimals: the rows from stock level 0 on, where the recursion starts,
    and with N the recursion continued N stock levels (`CONTINUED_ROW_WORK`)
    and each row's availability."""
    in_decimal = raised_precision_needed(params, raised_precision=raised_precision)
    start = as_work(first_stock_level(params))
    rows = as_work(params.max_stock_level + 1)
    fleet = params.number_of_systems
    lam_t = params.demand_rate * params.repair_turnaround_time
    table = table_work(rows, lam_t, in_decimal=in_decimal, first=start)
    if not fleet or table == math.inf:
        return finite_or_inf(table)
    if in_decimal:
        continued = as_work(fleet) * CONTINUED_ROW_WORK
    else:
        first = max(rows, as_work(fleet))
        continued = poisson_levels_read(lam_t, first, first + rows) * SUMMED_ROW_WORK
    return finite_or_inf(table + continued + (rows - start) * AVAILABILITY_ROW_WORK[in_decimal])


# the columns of a backorder table that its pipeline decides, by name, one
# value per stock level: what a model computes with inside its loops, and a
# table is made of (`columns_table`)
Columns = dict[str, np.ndarray]


def columns_table(columns: Columns, name: str, unit_price: float, first: int = 0) -> pd.DataFrame:
    """The backorder table of the item `name` at `unit_price` with these
    columns, whose rows start at stock level `first`."""
    levels = pd.RangeIndex(first, first + len(columns["p"]), name="stock_level")
    return pd.DataFrame(
        {
            "item": name,
            **columns,
            "unit_price": unit_price,
            "cumulative_cost": unit_price * np.arange(levels.start, levels.stop, dtype=float),
        },
        index=levels,
    )


def backorder_table(
    params: SingleBaseSingleLRUInput, *, raised_precision: bool = False, decimal_values: bool = False
) -> pd.DataFrame:
    """Backorder/purchase table for stock levels s = 0..max_stock_level, or
    from `first_stock_level` on: the same rows, without those before them.

    Row s is the state after s units are owned; buying the s-th unit is what
    moves the system from row s-1 to row s, so rows s >= 1 double as the
    purchase order (this is the single-item degenerate case of the general
    "which item to buy next" sequence later models will produce).

    P(X = s), (1.3), is carried as its logarithm, log P(X = 0) = -lambda*T
    (`log_probabilities`), and exponentiated once, for the `p` column.

    In doubles, R, EBO and VBO of every row are computed from their
    definitions, (1.6) and (1.9) (`logistics_optim.tails`), and with
    `number_of_systems` N, `availability`, after `expected_backorders`, is
    the expected share of systems up, 1 - (EBO(s) - EBO(s + N)) / N
    (`logistics_optim.tails.share_up`).

    With `raised_precision`, R, EBO and VBO follow from `p` by the
    recursions (1.7), (1.11) and (1.18) in `DECIMAL_DIGITS`-digit
    arithmetic, the results rounded to doubles (`decimal_values` keeps them
    as `Decimal`); with N the recursion runs on N stock levels past
    `max_stock_level`, from the same logarithms, keeping only the EBO it
    needs (`expected_backorders_beyond`), and the availability is
    `share_up_availability` of `systems_down_from_backorders`.
    `ValueError` if the product is not finite, or with `raised_precision`
    above `DECIMALS_RESOLVE_UP_TO` (`check_computable`).
    """
    columns = backorder_columns(params, raised_precision=raised_precision, decimal_values=decimal_values)
    return columns_table(columns, params.item_name, params.unit_price, first_stock_level(params))


def backorder_columns(
    params: SingleBaseSingleLRUInput, *, raised_precision: bool = False, decimal_values: bool = False
) -> Columns:
    """`backorder_table`'s computation: its columns as arrays, of `Decimal`s
    with `decimal_values`."""
    check_computable(params, raised_precision=raised_precision)
    lam_t = params.demand_rate * params.repair_turnaround_time
    fleet = params.number_of_systems
    first, s_max = first_stock_level(params), params.max_stock_level

    if not raised_precision_needed(params, raised_precision=raised_precision):
        return _double_columns(lam_t, first, s_max, fleet)
    with localcontext(decimal_context()):
        lam_t = Decimal(lam_t)
        log_p = log_probabilities(lam_t, s_max)
        p = [value.exp() for value in log_p]
        r, ebo, vbo = _recursion(lam_t, p)
        columns = {
            "p": p,
            "backorder_prob": r,
            "no_backorder_prob": [1 - x for x in r],
            "expected_backorders": ebo,
        }
        if fleet:
            # (1.5) continued past the table from its logarithms, for EBO(s + N)
            probabilities = poisson_probabilities_beyond(lam_t, log_p[-1], s_max, fleet)
            beyond = expected_backorders_beyond(probabilities, r[-1], ebo[-1], s_max, fleet)
            down = systems_down_from_backorders(ebo, beyond, fleet)
            columns["availability"] = share_up_availability(pd.Series(down), fleet)
        columns["backorder_variance"] = vbo
    dtype = object if decimal_values else float
    # the recursions start at no stock, whatever the first row
    return {name: np.array(column[first:], dtype=dtype) for name, column in columns.items()}


def pipeline_key(params: SingleBaseSingleLRUInput) -> tuple:
    """What a backorder table's numbers depend on: two inputs with the same
    key have the same table but for `item`, `unit_price` and
    `cumulative_cost` (`backorder_tables`)."""
    mean = params.demand_rate * params.repair_turnaround_time
    return (mean, first_stock_level(params), params.max_stock_level, params.number_of_systems)


def backorder_tables(
    inputs: Iterable[SingleBaseSingleLRUInput], *, raised_precision: bool = False, decimal_values: bool = False
) -> list[pd.DataFrame]:
    """`backorder_table` of each input, in order, each distinct pipeline
    (`pipeline_key`) computed once: an input whose key came before gets a
    table of the same values with its own `item`, `unit_price` and
    `cumulative_cost`. Many items of a fleet share a pipeline."""
    inputs = list(inputs)
    columns = shared_backorder_columns(inputs, raised_precision=raised_precision, decimal_values=decimal_values)
    return [
        columns_table(own, params.item_name, params.unit_price, first_stock_level(params))
        for params, own in zip(inputs, columns, strict=True)
    ]


def shared_backorder_columns(
    inputs: Sequence[SingleBaseSingleLRUInput], *, raised_precision: bool = False, decimal_values: bool = False
) -> list[Columns]:
    """`backorder_columns` of each input, in order; inputs with the same
    `pipeline_key` share one computation, and its arrays."""
    computed: dict[tuple, Columns] = {}
    for params in inputs:
        key = pipeline_key(params)
        if key not in computed:
            computed[key] = backorder_columns(params, raised_precision=raised_precision, decimal_values=decimal_values)
    return [computed[pipeline_key(params)] for params in inputs]


def tables_work(inputs: Iterable[SingleBaseSingleLRUInput], *, raised_precision: bool = False) -> float:
    """The `work` of `backorder_tables` of these inputs: each distinct
    pipeline's table once, and a copy of it for every other input
    (`TABLE_COPY_WORK`, `COPY_ROW_WORK` a row)."""
    distinct: dict[tuple, SingleBaseSingleLRUInput] = {}
    copies = 0.0
    for params in inputs:
        key = pipeline_key(params)
        if key in distinct:
            copies += TABLE_COPY_WORK + as_work(table_rows(params)) * COPY_ROW_WORK
        else:
            distinct[key] = params
    tables = sum((work(params, raised_precision=raised_precision) for params in distinct.values()), 0.0)
    return finite_or_inf(tables + copies)


def _double_columns(lam_t: float, first: int, s_max: int, fleet: int | None) -> Columns:
    """The table's columns in doubles, from stock level `first` on: P(X = s) from its logarithm
    (`log_poisson`), R, EBO and VBO from their definitions
    (`logistics_optim.tails`), and with a
    fleet of N, EBO at the levels past the table that the availability
    reads, from the same definitions."""
    moments = poisson_backorder_moments(lam_t, first, s_max + 1)
    columns = {
        "p": moments.p,
        "backorder_prob": moments.r,
        "no_backorder_prob": moments.at_most,
        "expected_backorders": moments.ebo,
    }
    if fleet:
        # from the same level whatever `first`, so that a row's last digits do not depend on it
        from_level = max(s_max + 1, fleet)
        beyond = poisson_backorder_moments(lam_t, from_level, s_max + fleet + 1)
        unread = max(first + fleet - from_level, 0)
        beyond = type(beyond)(*(column[unread:] for column in beyond))
        columns["availability"] = share_up(moments, beyond, fleet)
    return columns | {"backorder_variance": moments.vbo}


def optimal_stock_level(table: pd.DataFrame, backorder_cost: float) -> int:
    """Smallest s minimizing q*EBO(s) + cumulative_cost(s) (Proposition 1.1).

    `backorder_cost` is q, the cost per grounded aircraft.
    """
    if backorder_cost <= 0:
        raise ValueError("backorder_cost (q) must be positive")
    unit_price = table["unit_price"].iloc[0]
    threshold = unit_price / backorder_cost
    matches = table.index[table["backorder_prob"] <= threshold]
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
