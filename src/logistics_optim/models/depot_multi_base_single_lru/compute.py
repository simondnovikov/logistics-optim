"""Model 3: the depot's and the bases' pipelines, the allocation over the
bases for a fixed depot stock, and the efficient curve.

Reference: Svanberg, Section 3, equations (3.1)-(3.28).
"""

from __future__ import annotations

import bisect
import math
import sys
from collections.abc import Callable, Iterable, Iterator
from decimal import Decimal, localcontext
from typing import Any

import pandas as pd

from ...availability import (
    availability_findings,
    fleet_systems_down,
    fleet_systems_down_work,
    in_range_check,
    insert_availability,
    share_up_availability,
)
from ...checks import Check, out_of_range
from ..single_base_multi_lru.compute import allocation_work, efficient_solutions
from ..single_base_single_lru.compute import (
    DECIMAL_DIGITS,
    DECIMAL_ROW_WORK,
    RAISED_PRECISION_ABOVE,
    as_work,
    backorder_table,
    basket_for_target,  # noqa: F401 - re-exported, generic over table shape
    decimal_context,
    finite_or_inf,
    table_work,
)
from ..single_base_single_lru.compute import (
    basket_for_availability_targets as _basket_for_availability_targets,
)
from ..single_base_single_lru.schema import SingleBaseSingleLRUInput
from .schema import DEPOT, DepotMultiBaseSingleLRUInput

DEPOT_STOCK = f"stock_level_{DEPOT}"


# in spares: a cost cap within this of k spares' cost buys k (0.3 / 0.1 is 2.9999999999999996 in doubles)
COST_CAP_TOLERANCE = 1e-9


def max_total_stock(params: DepotMultiBaseSingleLRUInput) -> int:
    """s^max: the largest number of spares, depot and bases together, that
    costs at most `cost_cap`, allowing `COST_CAP_TOLERANCE` spares."""
    return math.floor(params.cost_cap / params.unit_cost + COST_CAP_TOLERANCE)


def table_rows(params: DepotMultiBaseSingleLRUInput, *, raised_precision: bool = False) -> int:
    """Rows `analytic_efficient_curve` will have, known without computing
    it: one per total stock level 0..s^max."""
    return max_total_stock(params) + 1


# The work of one restricted curve beyond its tables and its allocation (the
# bases' pipeline moments, the curve's table, merging it into the best), in
# the unit of Model 1's `work`
CURVE_WORK = 2500.0
# and of each base's table and allocation at one depot stock, beyond their rows
BASE_WORK = 600.0
# of one point of the efficient curve, and of a row of a negative binomial table
POINT_WORK = 3.0
NEGATIVE_BINOMIAL_ROW_WORK = 2.0


def work(params: DepotMultiBaseSingleLRUInput, *, raised_precision: bool = False) -> float:
    """An upper bound, up to the constants measured for it, on the
    elementary steps `analytic_efficient_curve(params,
    raised_precision=raised_precision)` takes, known without running it.
    For each depot stock s_0 = 0..s^max, every base gets a table of s^max -
    s_0 + 1 rows (Model 1's `table_work`; a negative binomial one is about as
    long) and Model 2's allocation takes at most s^max - s_0 + 2 steps over
    them, each a point of the curve: the square of s^max times the number
    of bases; and `availability_work`."""
    top = as_work(max_total_stock(params))
    bases = len(params.bases)
    in_decimal = raised_precision_needed(params, raised_precision=raised_precision)
    base_rows = (top + 1) * (top + 2) / 2
    return finite_or_inf(
        table_work(top + 1, in_decimal=in_decimal)
        + (top + 1) * (CURVE_WORK + bases * BASE_WORK)
        + bases * base_rows * (DECIMAL_ROW_WORK if in_decimal else NEGATIVE_BINOMIAL_ROW_WORK)
        + allocation_work(base_rows + top + 1, bases, in_decimal=in_decimal)
        + base_rows * POINT_WORK
        + availability_work(params, in_decimal=in_decimal)
    )


def availability_work(params: DepotMultiBaseSingleLRUInput, *, in_decimal: bool) -> float:
    """`work`'s share for `systems_down`, nothing without
    `number_of_systems`: the depot's table again, and for each of the at
    most s^max + 1 depot stocks in the curve every base's table again,
    continued N levels further, and for each of its s^max + 1 rows `fleet_systems_down_work`."""
    if not params.number_of_systems:
        return 0.0
    top = as_work(max_total_stock(params))
    bases = len(params.bases)
    base_rows = (top + 1) * (top + 2) / 2 + (top + 1) * as_work(params.number_of_systems)
    return (
        table_work(top + 1, in_decimal=in_decimal)
        + (top + 1) * bases * BASE_WORK
        + bases * base_rows * (DECIMAL_ROW_WORK if in_decimal else NEGATIVE_BINOMIAL_ROW_WORK)
        + (top + 1) * fleet_systems_down_work(bases, params.number_of_systems, in_decimal=in_decimal)
    )


def depot_arrival_rate(params: DepotMultiBaseSingleLRUInput) -> float:
    """lambda_0: the bases' arrival rates added up."""
    return math.fsum(base.arrival_rate for base in params.bases)


def depot_time(params: DepotMultiBaseSingleLRUInput) -> float:
    """T_0: transport from a base to the depot, then repair (3.1)."""
    return params.transport_time_base_to_depot + params.mean_repair_time


def pipeline_means(params: DepotMultiBaseSingleLRUInput) -> dict[str, float]:
    """The largest mean of each pipeline the computation tabulates: the
    depot's (3.1), and each base's with no stock at the depot (3.13). Each
    distribution's probability of zero is at least exp(-mean)."""
    t_0 = depot_time(params)
    means = {DEPOT: depot_arrival_rate(params) * t_0}
    for base in params.bases:
        means[base.base_name] = base.arrival_rate * (params.transport_time_depot_to_base + t_0)
    return means


def check_computable(params: DepotMultiBaseSingleLRUInput) -> None:
    """`ValueError` if no table can be computed for this input: some
    pipeline's probability of zero is not representable even in
    `DECIMAL_DIGITS`-digit arithmetic."""
    context = decimal_context()
    for name, mean in pipeline_means(params).items():
        if not Decimal(-mean).exp(context).is_normal(context):
            raise ValueError(
                f"{name}: the mean number of units in its pipeline, {mean:g}, is beyond the range of the "
                f"recursions, which start from exp(-mean), even in {DECIMAL_DIGITS}-digit arithmetic"
            )


def raised_precision_needed(params: DepotMultiBaseSingleLRUInput, *, raised_precision: bool = False) -> bool:
    """Whether the computation runs in `DECIMAL_DIGITS`-digit arithmetic."""
    return raised_precision or max(pipeline_means(params).values()) > RAISED_PRECISION_ABOVE


def precompute(raw: object, params: DepotMultiBaseSingleLRUInput, *, raised_precision: bool = False) -> list[Check]:
    """How this input's table will be computed, as a record: the bases'
    input paths, the arithmetic and the bases' pipeline distribution.
    `ValueError` if it cannot be computed at all (`check_computable`)."""
    check_computable(params)
    paths = [check for base in getattr(raw, "bases", []) for check in base.path_checks()]
    means = pipeline_means(params)
    bases = {base.base_name for base in params.bases}
    return [*paths, *precision_checks(means, bases, raised_precision=raised_precision), _approximation_check(params)]


def precision_checks(means: dict[str, float], bases: set[str], *, raised_precision: bool) -> list[Check]:
    """The record of the arithmetic, from the largest mean of each pipeline
    (`pipeline_means`; a base's is the one with no stock at the depot): a
    `warning` for each above `RAISED_PRECISION_ABOVE`, or one `info` check."""
    in_decimal = (
        f"Every pipeline's recursion and the running totals of expected backorders are computed in "
        f"{DECIMAL_DIGITS}-digit decimal arithmetic, and the results rounded to doubles."
    )
    checks = [
        Check(
            "precompute",
            name,
            f"The mean number of units in its pipeline{' with no stock at the depot' if name in bases else ''} is "
            f"{mean:g}, above {RAISED_PRECISION_ABOVE:g}. The recursion starts from exp(-{mean:g}) or a larger "
            "value: double precision cannot represent that beyond about 708, and below that its rounding residue "
            "grows with the mean.",
            in_decimal,
            "warning",
        )
        for name, mean in means.items()
        if mean > RAISED_PRECISION_ABOVE
    ]
    if checks:
        return checks
    if raised_precision:
        return [Check("precompute", "all", "Raised precision was requested.", in_decimal, "info")]
    largest = max(means, key=means.get)
    return [
        Check(
            "precompute",
            "all",
            f"The mean number of units in every pipeline is at most {RAISED_PRECISION_ABOVE:g} "
            f"(the largest, {largest}'s, is {means[largest]:g}).",
            "The computation is run in double precision.",
            "info",
        )
    ]


def _approximation_check(params: DepotMultiBaseSingleLRUInput) -> Check:
    if params.approximation == "metric":
        decision = "Every base's pipeline is taken as Poisson (METRIC)."
    else:
        decision = (
            "A base's pipeline is taken as negative binomial with its mean and variance when the depot holds "
            "stock, and as Poisson when it holds none (VARI-METRIC)."
        )
    return Check("precompute", "all bases", f"The approximation is {params.approximation}.", decision, "info")


def postcheck(
    params: DepotMultiBaseSingleLRUInput, table: pd.DataFrame, *, raised_precision: bool = False
) -> list[Check]:
    """What the computed table shows that its reader has to know: values
    below zero, a total that goes up, or a depot backorder variance not
    above its mean where the depot holds stock, and an `availability` that
    is not what it has to be (`availability_findings`), with what would
    remove them."""
    findings = postcheck_findings(params, table)
    if params.number_of_systems:
        findings += availability_findings(table, params.number_of_systems)
    return decide_postcheck(findings, params, table, raised_precision=raised_precision)


def postcheck_findings(
    params: DepotMultiBaseSingleLRUInput, table: pd.DataFrame, *, backorders: str = "expected_backorders"
) -> list[str]:
    """`postcheck`'s findings, one sentence each, with the bases' expected
    backorders read from the column `backorders`."""
    findings = out_of_range(
        table,
        {
            backorders: (0.0, None),
            "depot_expected_backorders": (0.0, None),
            "depot_backorder_variance": (0.0, None),
        },
    )
    rises = table[backorders].astype(float).diff() > 0
    if rises.any():
        findings.append(
            f"{backorders} goes up at {int(rises.sum())} of {len(table) - 1} total stock levels, "
            f"the first at {rises.idxmax()}."
        )
    if params.approximation == "vari-metric":
        flat = (table[DEPOT_STOCK] > 0) & (table["depot_backorder_variance"] <= table["depot_expected_backorders"])
        if flat.any():
            findings.append(
                f"depot_backorder_variance is not above depot_expected_backorders in {int(flat.sum())} of "
                f"{len(table)} rows where the depot holds stock, the first at total stock {flat.idxmax()}, "
                "although the source's analysis has it above there; at that depot stock the bases' pipelines "
                "were taken as Poisson, the limit of the negative binomial as its variance approaches its mean."
            )
    if params.transport_time_depot_to_base == 0:
        empty = (table[DEPOT_STOCK] > 0) & (table["depot_expected_backorders"] <= 0)
        if empty.any():
            findings.append(
                f"depot_expected_backorders is not above zero in {int(empty.sum())} of {len(table)} rows, the "
                f"first at total stock {empty.idxmax()}; with no transport time from the depot the bases' "
                "pipelines were taken as empty there, although they hold a small positive number of units."
            )
    return findings


def decide_postcheck(
    findings: list[str], params: DepotMultiBaseSingleLRUInput, table: pd.DataFrame, *, raised_precision: bool = False
) -> list[Check]:
    """The findings as `warning` checks, suggesting raised precision when the
    table was computed in doubles, or `in_range_check` when there are none."""
    if not findings:
        return [in_range_check(table, "all")]
    if raised_precision_needed(params, raised_precision=raised_precision):
        decision = (
            f"These rows lie below what the recursions resolve even in {DECIMAL_DIGITS}-digit arithmetic; "
            "read their values as zero, or lower cost_cap."
        )
        return [Check("postcheck", "all", finding, decision, "warning") for finding in findings]
    decision = (
        "This is rounding residue of double-precision arithmetic at stock levels where the true value is close to "
        f"its bound. Computing this model at raised precision ({DECIMAL_DIGITS} digits) removes it."
    )
    return [Check("postcheck", "all", finding, decision, "warning", True) for finding in findings]


def depot_table(params: DepotMultiBaseSingleLRUInput, *, raised_precision: bool = False) -> pd.DataFrame:
    """Model 1's `backorder_table` for the depot (3.1): EBO_0 and VBO_0 for
    depot stock 0..s^max. At raised precision it holds `Decimal` values."""
    raised = raised_precision_needed(params, raised_precision=raised_precision)
    depot = SingleBaseSingleLRUInput(
        arrival_rate=depot_arrival_rate(params),
        mean_repair_time=depot_time(params),
        unit_cost=params.unit_cost,
        max_stock_level=max_total_stock(params),
        item_name=DEPOT,
    )
    return backorder_table(depot, raised_precision=raised, decimal_values=raised)


def pipeline_moments(params: DepotMultiBaseSingleLRUInput, depot_ebo: float, depot_vbo: float) -> pd.DataFrame:
    """Mean (3.8) and variance (3.9) of each base's pipeline, given the
    depot's EBO_0(s_0) and VBO_0(s_0), in their arithmetic (`float` or
    `Decimal`, within `decimal_context()`); index `base_name`."""
    number = type(depot_ebo)
    lam_0 = sum(number(base.arrival_rate) for base in params.bases)
    t_db = number(params.transport_time_depot_to_base)
    rows = []
    for base in params.bases:
        lam_j = number(base.arrival_rate)
        mean = lam_j * (t_db + depot_ebo / lam_0)
        rows.append(
            {
                "base_name": base.base_name,
                "pipeline_time": t_db + depot_ebo / lam_0,
                "mean": mean,
                "variance": mean + (lam_j / lam_0) ** 2 * (depot_vbo - depot_ebo),
            }
        )
    return pd.DataFrame(rows).set_index("base_name")


def negative_binomial_table(
    name: str, mean: float, ratio: float, unit_cost: float, max_stock_level: int
) -> pd.DataFrame:
    """A base's backorder table for s = 0..max_stock_level when its pipeline
    is negative binomial with this mean and variance-to-mean `ratio` V > 1:
    probabilities by (3.14)-(3.15), then Model 1's recursions for the
    shortage probability and EBO. In the arithmetic of `mean` and `ratio`."""
    p = [ratio ** (-mean / (ratio - 1))] * (max_stock_level + 1)
    r = [1 - p[0]] * (max_stock_level + 1)
    ebo = [mean] * (max_stock_level + 1)
    for k in range(max_stock_level):
        p[k + 1] = (mean + (ratio - 1) * k) / (ratio * (k + 1)) * p[k]
        r[k + 1] = r[k] - p[k + 1]
        ebo[k + 1] = ebo[k] - r[k]
    stock_level = pd.RangeIndex(max_stock_level + 1, name="stock_level")
    return pd.DataFrame(
        {
            "item": name,
            "p": p,
            "shortage_prob": r,
            "expected_backorders": ebo,
            "unit_cost": unit_cost,
            "cumulative_cost": [unit_cost * s for s in stock_level],
        },
        index=stock_level,
    )


def empty_pipeline_table(name: str, mean: float, unit_cost: float, max_stock_level: int) -> pd.DataFrame:
    """A base's backorder table when its pipeline mean is not positive: no
    transport time from the depot and no depot backorders in the arithmetic
    used, so the pipeline holds nothing and nothing is backordered. `mean`
    only gives the arithmetic (`float` or `Decimal`)."""
    zero = mean * 0
    stock_level = pd.RangeIndex(max_stock_level + 1, name="stock_level")
    return pd.DataFrame(
        {
            "item": name,
            "p": [zero + 1] + [zero] * max_stock_level,
            "shortage_prob": [zero] * (max_stock_level + 1),
            "expected_backorders": [zero] * (max_stock_level + 1),
            "unit_cost": unit_cost,
            "cumulative_cost": [unit_cost * s for s in stock_level],
        },
        index=stock_level,
    )


def base_pipelines(
    params: DepotMultiBaseSingleLRUInput, depot_stock: int, depot_ebo: float, depot_vbo: float
) -> dict[str, tuple]:
    """The distribution each base's pipeline is taken as, given the depot's
    EBO_0 and VBO_0 at `depot_stock` (see `base_tables`): `("empty",
    mean)`, `("poisson", pipeline_time)` with the time as a double, or
    `("negative binomial", mean, ratio)`, in the arithmetic of the depot
    values (within `decimal_context()` for `Decimal`s)."""
    pipelines = {}
    with localcontext(decimal_context()):
        moments = pipeline_moments(params, depot_ebo, depot_vbo)
        for base in params.bases:
            mean, variance, pipeline_time = moments.loc[base.base_name, ["mean", "variance", "pipeline_time"]]
            if mean <= 0:
                pipelines[base.base_name] = ("empty", mean)
                continue
            ratio = variance / mean
            if params.approximation == "metric" or depot_stock == 0 or ratio <= 1:
                pipelines[base.base_name] = ("poisson", float(pipeline_time))
            else:
                pipelines[base.base_name] = ("negative binomial", mean, ratio)
    return pipelines


def base_tables(
    params: DepotMultiBaseSingleLRUInput,
    depot_stock: int,
    depot_ebo: float,
    depot_vbo: float,
    *,
    raised_precision: bool = False,
    levels: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Each base's backorder table for base stock 0..s^max - depot_stock
    (0..`levels` if given), given the depot's EBO_0 and VBO_0 at
    `depot_stock` (`base_pipelines`). A Poisson pipeline
    (3.10) is Model 1's `backorder_table` with T_j = T_db + EBO_0/lambda_0;
    a negative binomial one is `negative_binomial_table`. Where the
    variance-to-mean ratio comes out at most 1 with the depot holding stock,
    which (3.11)-(3.12) rule out and only rounding produces, the Poisson
    limit (3.16)-(3.17) is used. Where the mean is not positive (no transport
    time from the depot and EBO_0 at or below zero in the arithmetic used),
    `empty_pipeline_table`. At raised precision the tables hold
    `Decimal` values, and `depot_ebo`/`depot_vbo` must be `Decimal`s."""
    raised = raised_precision_needed(params, raised_precision=raised_precision)
    if levels is None:
        levels = max_total_stock(params) - depot_stock
    pipelines = base_pipelines(params, depot_stock, depot_ebo, depot_vbo)
    tables = {}
    with localcontext(decimal_context()):
        for base in params.bases:
            kind, *values = pipelines[base.base_name]
            if kind == "empty":
                tables[base.base_name] = empty_pipeline_table(base.base_name, values[0], params.unit_cost, levels)
            elif kind == "poisson":
                poisson = SingleBaseSingleLRUInput(
                    arrival_rate=base.arrival_rate,
                    mean_repair_time=values[0],
                    unit_cost=params.unit_cost,
                    max_stock_level=levels,
                    item_name=base.base_name,
                )
                tables[base.base_name] = backorder_table(poisson, raised_precision=raised, decimal_values=raised)
            else:
                tables[base.base_name] = negative_binomial_table(base.base_name, *values, params.unit_cost, levels)
    return tables


def pipeline_step(arrival_rate: float, pipeline: tuple, table: pd.DataFrame) -> Callable[[int, Any], Any]:
    """The step of a base's table past its last row, P(X = k + 1) from
    P(X = k), for its pipeline (`base_pipelines`) and in the table's
    arithmetic: (1.5) for a Poisson pipeline, (3.15) for a negative
    binomial one, zero for an empty one."""
    kind, *values = pipeline
    if kind == "empty":
        return lambda k, p_k: p_k * 0
    if kind == "negative binomial":
        mean, ratio = values
        return lambda k, p_k: (mean + (ratio - 1) * k) / (ratio * (k + 1)) * p_k
    lam_t = arrival_rate * values[0]
    if isinstance(table["p"].iloc[-1], Decimal):
        lam_t = Decimal(lam_t)
    return lambda k, p_k: lam_t * p_k / (k + 1)


def _fixed_depot_solutions(
    params: DepotMultiBaseSingleLRUInput, depot: pd.DataFrame, depot_stock: int, *, raised_precision: bool
) -> pd.DataFrame:
    depot_ebo = depot.loc[depot_stock, "expected_backorders"]
    depot_vbo = depot.loc[depot_stock, "backorder_variance"]
    tables = base_tables(params, depot_stock, depot_ebo, depot_vbo, raised_precision=raised_precision)
    levels = max_total_stock(params) - depot_stock
    allocation = efficient_solutions(tables, params.unit_cost * max(levels, 1)).loc[:levels]
    total_stock = pd.Index(allocation.index + depot_stock, name="total_stock")
    stock = allocation.filter(like="stock_level_").set_index(total_stock)
    return pd.DataFrame(
        {
            DEPOT_STOCK: depot_stock,
            **stock,
            "base_purchased": allocation["item_purchased"].to_numpy(),
            "marginal_value": allocation["marginal_value"].to_numpy(),
            "cumulative_cost": params.unit_cost * total_stock.to_numpy(),
            "expected_backorders": allocation["expected_backorders"].to_numpy(),
            "depot_expected_backorders": float(depot_ebo),
            "depot_backorder_variance": float(depot_vbo),
        },
        index=total_stock,
    )


def fixed_depot_solutions(
    params: DepotMultiBaseSingleLRUInput, depot_stock: int, *, raised_precision: bool = False
) -> pd.DataFrame:
    """Section 3.4: with `depot_stock` spares at the depot, Model 2's
    `efficient_solutions` over the bases' tables for k = 0..s^max -
    depot_stock base spares. One row per total stock (index `total_stock`,
    depot_stock + k): the stock at the depot and at each base, the base
    bought at that step, its quotient, the cost and F(s_0, k), plus the
    depot's EBO_0 and VBO_0."""
    if not 0 <= depot_stock <= max_total_stock(params):
        raise ValueError(f"depot_stock must be between 0 and {max_total_stock(params)}")
    check_computable(params)
    raised = raised_precision_needed(params, raised_precision=raised_precision)
    return _fixed_depot_solutions(params, depot_table(params, raised_precision=raised), depot_stock, raised_precision=raised)


def restricted_curves(params: DepotMultiBaseSingleLRUInput, *, raised_precision: bool = False) -> Iterator[pd.DataFrame]:
    """`fixed_depot_solutions` for depot stock 0, 1, ..., s^max, in turn."""
    check_computable(params)
    raised = raised_precision_needed(params, raised_precision=raised_precision)
    depot = depot_table(params, raised_precision=raised)
    for depot_stock in range(max_total_stock(params) + 1):
        yield _fixed_depot_solutions(params, depot, depot_stock, raised_precision=raised)


def efficient_curve(restricted: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Section 3.5 from the restricted curves (`fixed_depot_solutions`
    tables, one per depot stock): at each total stock, the row with the
    least expected backorders (3.28) — of equal ones, the one met first —
    and `efficient`, whether its point (cost, expected backorders) lies on
    the southwestern boundary of the convex hull of all of them (a vertex
    or on an edge).

    Takes the tables, not the schema, so the same function runs on
    restricted curves computed any other way."""
    best = None
    for table in restricted:
        table = table.drop(columns=["base_purchased", "marginal_value"], errors="ignore")
        if best is None:
            best = table.copy()
            continue
        new = table.index.difference(best.index)
        shared = table.index.intersection(best.index)
        better = shared[
            table.loc[shared, "expected_backorders"].to_numpy() < best.loc[shared, "expected_backorders"].to_numpy()
        ]
        best.loc[better] = table.loc[better]
        best = pd.concat([best, table.loc[new]]).sort_index()
    if best is None:
        raise ValueError("restricted must hold at least one table")
    best["efficient"] = southwest_boundary(best["cumulative_cost"].tolist(), best["expected_backorders"].tolist())
    return best


# a point counts as lying on a hull edge within this share of the edge's drop
COLLINEAR_TOLERANCE = 1e-9
# and within this many units in the last place of the edge's height there
ROUNDING_ULPS = 64


def southwest_boundary(x: list[float], y: list[float]) -> list[bool]:
    """The points on the southwestern boundary of the convex hull (given
    with x ascending, and y ascending among equal x), from the first point
    to the first lowest one: its vertices and the points lying on its
    edges, within `COLLINEAR_TOLERANCE` of the edge's drop plus
    `ROUNDING_ULPS` of rounding. Equal points are all on it or all off it."""
    end = min(range(len(y)), key=y.__getitem__)
    # the vertices, with no tolerance: a point kept for being nearly on an edge would let the
    # next turn be judged against a segment of rounding noise
    vertices: list[int] = []
    for i in range(end + 1):
        while len(vertices) >= 2:
            a, b = vertices[-2], vertices[-1]
            if (x[b] - x[a]) * (y[i] - y[a]) > (y[b] - y[a]) * (x[i] - x[a]):
                break
            vertices.pop()
        vertices.append(i)
    corners = [x[v] for v in vertices]
    on_boundary = []
    for px, py in zip(x, y):
        if px > x[end]:
            on_boundary.append(False)
            continue
        k = min(bisect.bisect_right(corners, px), len(vertices) - 1)
        a, b = vertices[max(k - 1, 0)], vertices[k]
        line = y[a] if x[b] == x[a] else y[a] + (y[b] - y[a]) * (px - x[a]) / (x[b] - x[a])
        # a share of the edge's drop, its shape not its height, and the rounding of the line itself
        allowance = COLLINEAR_TOLERANCE * abs(y[a] - y[b]) + ROUNDING_ULPS * sys.float_info.epsilon * abs(line)
        on_boundary.append(py <= line + allowance)
    return on_boundary


def analytic_efficient_curve(params: DepotMultiBaseSingleLRUInput, *, raised_precision: bool = False) -> pd.DataFrame:
    """`efficient_curve(restricted_curves(params))`, at raised precision if
    asked, with `availability` when `number_of_systems` is given
    (`share_up_availability` of `systems_down`: the whole fleet's expected
    systems down); `ValueError` before anything is computed if the input
    cannot be (`check_computable`)."""
    check_computable(params)
    table = efficient_curve(restricted_curves(params, raised_precision=raised_precision))
    if params.number_of_systems is None:
        return table
    with localcontext(decimal_context()):
        down = systems_down(params, table, raised_precision=raised_precision)
        availability = share_up_availability(down, params.number_of_systems)
    return insert_availability(table, availability.astype(float))


def systems_down(
    params: DepotMultiBaseSingleLRUInput, table: pd.DataFrame, *, raised_precision: bool = False
) -> pd.Series:
    """E[min(B, N)] at each row of an efficient-curve `table`, B the bases'
    backorders added up and N = `number_of_systems`, the whole fleet: each
    base's backorders from the distribution its pipeline is taken as at
    the row's depot stock (`base_tables` up to the largest base stock
    there, continued past it by `pipeline_step`), the bases taken as independent
    (`fleet_systems_down`): this package's assumption, as the approximation
    gives no joint distribution of the bases; for two
    positively quadrant dependent bases it understates the share up
    against the same marginals joined as they are. In the arithmetic of
    the run (`Decimal`s at raised precision)."""
    raised = raised_precision_needed(params, raised_precision=raised_precision)
    fleet = params.number_of_systems
    depot = depot_table(params, raised_precision=raised)
    columns = [f"stock_level_{base.base_name}" for base in params.bases]
    down = pd.Series(None, index=table.index, dtype=object)
    for depot_stock, rows in table.groupby(DEPOT_STOCK, sort=False):
        depot_ebo = depot.loc[depot_stock, "expected_backorders"]
        depot_vbo = depot.loc[depot_stock, "backorder_variance"]
        levels = int(rows[columns].to_numpy().max())
        pipelines = base_pipelines(params, int(depot_stock), depot_ebo, depot_vbo)
        tables = base_tables(params, int(depot_stock), depot_ebo, depot_vbo, raised_precision=raised, levels=levels)
        steps = {
            base.base_name: pipeline_step(base.arrival_rate, pipelines[base.base_name], tables[base.base_name])
            for base in params.bases
        }
        with localcontext(decimal_context()):
            down[rows.index] = fleet_systems_down(tables, rows, fleet, steps)
    return down


def basket_for_availability_targets(table: pd.DataFrame, availability_targets: list[float]) -> pd.DataFrame:
    """Model 1's function of the same name on the efficient-curve table,
    with its `stock_level` column renamed to `total_stock`: the cheapest
    total stock whose best split meets each target. Model 3 has a stock
    level per location instead (`stock_level_depot`, `stock_level_<base>`)."""
    baskets = _basket_for_availability_targets(table, availability_targets)
    return baskets.rename(columns={"stock_level": "total_stock"})
