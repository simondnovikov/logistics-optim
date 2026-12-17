"""Model 3: the depot's and the bases' pipelines, the allocation over the
bases for a fixed depot stock, and the efficient curve.

Reference: Svanberg, Section 3, equations (3.1)-(3.28).
"""

from __future__ import annotations

import bisect
import math
import sys
from collections.abc import Iterable, Iterator, Sequence
from decimal import Decimal, localcontext

import numpy as np
import pandas as pd

from ...availability import (
    Distribution,
    availability_findings,
    decimal_fleet_systems_down,
    fleet_systems,
    fleet_systems_down_work,
    insert_availability,
    pooled_units_checks,
    share_up_availability,
)
from ...checks import Check, out_of_range
from ...negative_binomial import decimal_log_negative_binomial
from ...precision import (
    check_pipelines_computable,
    decimal_context,
    pipeline_precision_checks,
    rounded_sum,
    rounding_checks,
)
from ...tails import levels_beyond, negative_binomial_backorder_moments
from ..single_base_multi_lru.compute import allocation_work, efficient_solutions
from ..single_base_single_lru.compute import (
    DECIMAL_TABLE_ROW_WORK,
    LEVEL_BEYOND_WORK,
    SUMMED_ROW_WORK,
    as_work,
    backorder_table,
    basket_for_target,  # noqa: F401 - re-exported, generic over table shape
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
# of one point of the efficient curve
POINT_WORK = 3.0


def least_backorders(mean: float, stock: float) -> float:
    """At least the expected backorders of a pipeline with this mean at any
    stock up to `stock`: EBO(s) >= E[X] - s."""
    return max(0.0, mean - stock)


def most_variance_excess(mean: float, stock: float) -> float:
    """At least VBO(s) - EBO(s) of a Poisson pipeline with this mean at any
    stock up to `stock`: VBO is at most the mean, and EBO at least the mean
    less the stock."""
    return min(mean, stock)


def most_relative_excess(mean: float) -> float:
    """At least (VBO(s) - EBO(s)) / EBO(s) of a Poisson pipeline with this
    mean at any stock: its standard deviation plus 1 (checked over means
    from 1e-8 to 1e7, where it is at most 0.87 of that)."""
    return math.sqrt(mean) + 1


def base_pipeline_bounds(params: DepotMultiBaseSingleLRUInput) -> dict[float, tuple[float, float, float]]:
    """For each arrival rate a base has, at most the least and at least the
    largest mean its pipeline can have at any depot stock up to s^max, and
    at least its largest variance-to-mean ratio, 1 + share (VBO_0 - EBO_0)
    / (lambda_0 T_db + EBO_0) by (3.8)-(3.9), share its part of lambda_0."""
    rates = {base.arrival_rate for base in params.bases}
    total, time = depot_arrival_rate(params), params.transport_time_depot_to_base
    depot, top = total * depot_time(params), as_work(max_total_stock(params))
    least = total * time + least_backorders(depot, top)
    most = 0.0
    if params.approximation != "metric":
        most = most_relative_excess(depot)
        if least > 0:
            most = min(most, most_variance_excess(depot, top) / least)
    return {
        rate: (rate / total * least, rate * (time + depot_time(params)), 1 + rate / total * most) for rate in rates
    }


def distinct_bases(params: DepotMultiBaseSingleLRUInput) -> int:
    """How many tables `base_tables` computes at one depot stock: one per
    arrival rate."""
    return len({base.arrival_rate for base in params.bases})


def _base_tables_work(params: DepotMultiBaseSingleLRUInput, *, fleet: float, in_decimal: bool) -> float:
    """The work of the rows of every depot stock's `base_tables`, each
    continued `fleet` levels, and in doubles of the levels beyond them they
    read (`logistics_optim.tails.levels_beyond`), for the levels `fleet`
    above the rows too."""
    tables = as_work(max_total_stock(params)) + 1
    rows = distinct_bases(params) * (tables * (tables + 1) / 2 + tables * fleet)
    if in_decimal:
        return rows * DECIMAL_TABLE_ROW_WORK
    beyond = 0.0
    for least, mean, ratio in base_pipeline_bounds(params).values():
        beyond += levels_beyond(mean, ratio, tables + fleet, least_mean=least)
        if fleet:
            beyond += levels_beyond(mean, ratio, tables + fleet, least_mean=least, from_zero=False)
    return rows * SUMMED_ROW_WORK + tables * beyond * LEVEL_BEYOND_WORK


def work(params: DepotMultiBaseSingleLRUInput, *, raised_precision: bool = False) -> float:
    """An upper bound, up to the constants measured for it, on the
    elementary steps `analytic_efficient_curve(params,
    raised_precision=raised_precision)` takes, known without running it.
    For each depot stock s_0 = 0..s^max, every distinct base gets a table of
    s^max - s_0 + 1 rows and the levels beyond them it reads, and Model 2's
    allocation takes at most s^max - s_0 + 2 steps over all the bases, each
    a point of the curve: the square of s^max times the number of bases;
    and `availability_work`."""
    top = as_work(max_total_stock(params))
    bases = len(params.bases)
    base_rows = (top + 1) * (top + 2) / 2
    return finite_or_inf(
        table_work(top + 1, pipeline_means(params)[DEPOT], in_decimal=raised_precision)
        + (top + 1) * (CURVE_WORK + bases * BASE_WORK)
        + _base_tables_work(params, fleet=0.0, in_decimal=raised_precision)
        + allocation_work(base_rows + top + 1, bases, in_decimal=raised_precision)
        + base_rows * POINT_WORK
        + availability_work(params, in_decimal=raised_precision)
    )


def availability_work(params: DepotMultiBaseSingleLRUInput, *, in_decimal: bool) -> float:
    """`work`'s share for `systems_down`, nothing without
    `number_of_systems`: the depot's table again, and for each of the at
    most s^max + 1 depot stocks in the curve every base's table again,
    continued N levels further, and for each of its s^max + 1 rows
    `fleet_systems_down_work`."""
    if not params.number_of_systems:
        return 0.0
    top = as_work(max_total_stock(params))
    bases = len(params.bases)
    fleet = as_work(params.number_of_systems)
    tables = _base_tables_work(params, fleet=fleet, in_decimal=in_decimal)
    if in_decimal:
        # a table bases share is continued for each of them
        tables += (bases - distinct_bases(params)) * (top + 1) * fleet * DECIMAL_TABLE_ROW_WORK
    return (
        table_work(top + 1, pipeline_means(params)[DEPOT], in_decimal=in_decimal)
        + (top + 1) * bases * BASE_WORK
        + tables
        + (top + 1) * fleet_systems_down_work(bases, params.number_of_systems, in_decimal=in_decimal)
    )


def depot_arrival_rate(params: DepotMultiBaseSingleLRUInput) -> float:
    """lambda_0: the bases' arrival rates added up, infinite beyond a double."""
    return rounded_sum([base.arrival_rate for base in params.bases])


def depot_time(params: DepotMultiBaseSingleLRUInput) -> float:
    """T_0: transport from a base to the depot, then repair (3.1)."""
    return params.transport_time_base_to_depot + params.mean_repair_time


def pipeline_means(params: DepotMultiBaseSingleLRUInput) -> dict[str, float]:
    """The largest mean of each pipeline the computation tabulates: the
    depot's (3.1), and each base's with no stock at the depot (3.13)."""
    t_0 = depot_time(params)
    means = {DEPOT: depot_arrival_rate(params) * t_0}
    for base in params.bases:
        means[base.base_name] = base.arrival_rate * (params.transport_time_depot_to_base + t_0)
    return means


def check_computable(params: DepotMultiBaseSingleLRUInput, *, raised_precision: bool = False) -> None:
    """`ValueError` if no table can be computed for this input: some
    pipeline's mean is not a finite double or, with `raised_precision`, is
    beyond what `DECIMAL_DIGITS`-digit arithmetic resolves
    (`check_pipelines_computable`)."""
    check_pipelines_computable(pipeline_means(params), raised_precision=raised_precision)


def raised_precision_needed(params: DepotMultiBaseSingleLRUInput, *, raised_precision: bool = False) -> bool:
    """Whether the computation runs in `DECIMAL_DIGITS`-digit arithmetic:
    only when asked. Doubles compute every row from the definitions, which
    keep their relative precision at any mean and any stock."""
    return raised_precision


def precompute(raw: object, params: DepotMultiBaseSingleLRUInput, *, raised_precision: bool = False) -> list[Check]:
    """How this input's table will be computed, as a record: the bases'
    input paths, the arithmetic and the bases' pipeline distribution.
    `ValueError` if it cannot be computed at all (`check_computable`)."""
    check_computable(params, raised_precision=raised_precision)
    paths = [check for base in getattr(raw, "bases", []) for check in base.path_checks()]
    pooled = pooled_units_checks(params.item_name, raw.items[0].quantity_per_system, params.number_of_systems) if hasattr(raw, "items") else []
    return [
        *paths,
        *pooled,
        *precision_checks(pipeline_means(params), raised_precision=raised_precision),
        _approximation_check(params),
    ]


def precision_checks(means: dict[str, float], *, raised_precision: bool) -> list[Check]:
    """`pipeline_precision_checks` of the largest mean of each pipeline
    (`pipeline_means`)."""
    return pipeline_precision_checks(
        means,
        raised_precision=raised_precision,
        computed="Every pipeline's recursion and the totals of expected backorders",
    )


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
    below zero, a total that goes up, or a depot backorder variance
    below its mean where the depot holds stock, and an `availability` that
    is not what it has to be (`availability_findings`), with what would
    remove them."""
    findings = postcheck_findings(params, table)
    if params.number_of_systems:
        findings += availability_findings(table, params.number_of_systems)
    return rounding_checks(findings, table, in_decimal=raised_precision, empty=empty_findings(params, table))


# a variance below its mean by at most this share of it is equal to it up to rounding
VARIANCE_TOLERANCE = 1e-12


def variance_below_mean(variance: pd.Series, mean: pd.Series) -> pd.Series:
    """Where a backorder variance, not itself below zero, is below its mean
    by more than rounding, which the source's analysis rules out."""
    return (variance >= 0) & (variance < mean - VARIANCE_TOLERANCE * mean.abs())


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
        under = (table[DEPOT_STOCK] > 0) & variance_below_mean(
            table["depot_backorder_variance"], table["depot_expected_backorders"]
        )
        if under.any():
            findings.append(
                f"depot_backorder_variance is below depot_expected_backorders in {int(under.sum())} of "
                f"{len(table)} rows where the depot holds stock, the first at total stock {under.idxmax()}, "
                "although the source's analysis has it above there; at that depot stock the bases' pipelines "
                "were taken as Poisson, the limit of the negative binomial as its variance approaches its mean."
            )
    return findings


def empty_findings(params: DepotMultiBaseSingleLRUInput, table: pd.DataFrame) -> list[str]:
    """The rows where the bases' pipelines were taken as empty, a sentence,
    if there are any: with no transport time from the depot, and the
    depot's expected backorders not above zero as a double."""
    if params.transport_time_depot_to_base > 0:
        return []
    empty = (table[DEPOT_STOCK] > 0) & (table["depot_expected_backorders"] <= 0)
    if not empty.any():
        return []
    finding = (
        f"depot_expected_backorders is not above zero in {int(empty.sum())} of {len(table)} rows, the "
        f"first at total stock {empty.idxmax()}; with no transport time from the depot the bases' "
        "pipelines were taken as empty there, although they hold a small positive number of units."
    )
    return [finding]


def depot_table(params: DepotMultiBaseSingleLRUInput, *, raised_precision: bool = False) -> pd.DataFrame:
    """Model 1's `backorder_table` for the depot (3.1): EBO_0 and VBO_0 for
    depot stock 0..s^max. At raised precision it holds `Decimal` values."""
    depot = SingleBaseSingleLRUInput(
        arrival_rate=depot_arrival_rate(params),
        mean_repair_time=depot_time(params),
        unit_cost=params.unit_cost,
        max_stock_level=max_total_stock(params),
        item_name=DEPOT,
    )
    return backorder_table(depot, raised_precision=raised_precision, decimal_values=raised_precision)


def pipeline_moments(params: DepotMultiBaseSingleLRUInput, depot_ebo: float, depot_vbo: float) -> pd.DataFrame:
    """Mean (3.8) and variance (3.9) of each base's pipeline, given the
    depot's EBO_0(s_0) and VBO_0(s_0), in their arithmetic (`float` or
    `Decimal`, within `decimal_context()`); index `base_name`. `excess` is
    the variance less the mean, over the mean, formed without adding it to
    the mean, which would round it away where it is small."""
    number = type(depot_ebo)
    lam_0 = sum(number(base.arrival_rate) for base in params.bases)
    t_db = number(params.transport_time_depot_to_base)
    rows = []
    for base in params.bases:
        lam_j = number(base.arrival_rate)
        mean = lam_j * (t_db + depot_ebo / lam_0)
        above = (lam_j / lam_0) ** 2 * (depot_vbo - depot_ebo)
        rows.append(
            {
                "base_name": base.base_name,
                "pipeline_time": t_db + depot_ebo / lam_0,
                "mean": mean,
                "variance": mean + above,
                "excess": above / mean if mean > 0 else mean * 0,
            }
        )
    return pd.DataFrame(rows).set_index("base_name")


def negative_binomial_table(
    name: str, mean: float, excess: float, unit_cost: float, max_stock_level: int
) -> pd.DataFrame:
    """A base's backorder table for s = 0..max_stock_level when its pipeline
    is negative binomial with this mean and `excess` V - 1, its
    variance-to-mean ratio V less 1, above 0, (3.14)-(3.15). In doubles the shortage probability and EBO of every row
    are summed from their definitions, as Model 1's are
    (`logistics_optim.tails.negative_binomial_backorder_moments`); for a
    `Decimal` mean and excess they follow by Model 1's recursions from the
    probabilities, carried as their logarithms
    (`decimal_log_negative_binomial`), in the active decimal context."""
    if isinstance(mean, Decimal):
        p = [log.exp() for log in decimal_log_negative_binomial(mean, excess, max_stock_level + 1)]
        r = [1 - p[0]] * (max_stock_level + 1)
        ebo = [mean] * (max_stock_level + 1)
        for k in range(max_stock_level):
            r[k + 1] = r[k] - p[k + 1]
            ebo[k + 1] = ebo[k] - r[k]
    else:
        p, r, ebo, *_ = negative_binomial_backorder_moments(mean, excess, 0, max_stock_level + 1)
    return _pipeline_table(name, p, r, ebo, unit_cost)


def _pipeline_table(name: str, p: Sequence, r: Sequence, ebo: Sequence, unit_cost: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item": name,
            "p": p,
            "shortage_prob": r,
            "expected_backorders": ebo,
            "unit_cost": unit_cost,
            "cumulative_cost": unit_cost * np.arange(len(p), dtype=float),
        },
        index=pd.RangeIndex(len(p), name="stock_level"),
    )


def empty_pipeline_table(name: str, mean: float, unit_cost: float, max_stock_level: int) -> pd.DataFrame:
    """A base's backorder table when its pipeline mean is not positive: no
    transport time from the depot and no depot backorders in the arithmetic
    used, so the pipeline holds nothing and nothing is backordered. `mean`
    only gives the arithmetic (`float` or `Decimal`)."""
    zero = mean * 0
    zeros = [zero] * (max_stock_level + 1)
    return _pipeline_table(name, [zero + 1] + zeros[1:], zeros, zeros, unit_cost)


def base_pipelines(
    params: DepotMultiBaseSingleLRUInput, depot_stock: int, depot_ebo: float, depot_vbo: float
) -> dict[str, tuple]:
    """The distribution each base's pipeline is taken as, given the depot's
    EBO_0 and VBO_0 at `depot_stock` (see `base_tables`): `("empty",
    mean)`, `("poisson", pipeline_time)` with the time as a double, or
    `("negative binomial", mean, excess)` (`pipeline_moments`), in the arithmetic of the depot
    values (within `decimal_context()` for `Decimal`s)."""
    pipelines = {}
    with localcontext(decimal_context()):
        moments = pipeline_moments(params, depot_ebo, depot_vbo)
        for base_name, time, mean, _, excess in moments.itertuples():
            if mean <= 0:
                pipelines[base_name] = ("empty", mean)
                continue
            if params.approximation == "metric" or depot_stock == 0 or excess <= 0:
                pipelines[base_name] = ("poisson", float(time))
            else:
                pipelines[base_name] = ("negative binomial", mean, excess)
    return pipelines


def pipeline_distribution(arrival_rate: float, pipeline: tuple, number: type = float) -> Distribution:
    """A base's pipeline (`base_pipelines`) as its mean and
    excess, its variance-to-mean ratio less 1, as
    `logistics_optim.availability` takes it, in
    `number`s (`float` or `Decimal`): an excess of 0 for a Poisson pipeline,
    with Model 1's mean, `arrival_rate` times the pipeline time, and a mean
    of 0 for an empty one."""
    kind, *values = pipeline
    if kind == "empty":
        return number(0), number(0)
    if kind == "poisson":
        return number(arrival_rate * values[0]), number(0)
    return tuple(values)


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
    depot's variance does not come out above its mean with the depot holding
    stock, which (3.11)-(3.12) rule out but doubles give where both are next to the
    smallest one or the depot's pipeline is a tiny fraction of a unit, the Poisson
    limit (3.16)-(3.17) is used. Where the mean is not positive (no transport
    time from the depot and EBO_0 at or below zero in the arithmetic used),
    `empty_pipeline_table`. Bases with the same arrival rate have the same
    pipeline, and share one table, each with its own name. At raised precision the tables hold
    `Decimal` values, and `depot_ebo`/`depot_vbo` must be `Decimal`s."""
    if levels is None:
        levels = max_total_stock(params) - depot_stock
    pipelines = base_pipelines(params, depot_stock, depot_ebo, depot_vbo)
    tables: dict[str, pd.DataFrame] = {}
    computed: dict[tuple, pd.DataFrame] = {}
    with localcontext(decimal_context()):
        for base in params.bases:
            name, pipeline = base.base_name, pipelines[base.base_name]
            key = (base.arrival_rate, pipeline)
            if key in computed:
                tables[name] = computed[key].assign(item=name)
                continue
            kind, *values = pipeline
            if kind == "empty":
                table = empty_pipeline_table(name, values[0], params.unit_cost, levels)
            elif kind == "poisson":
                poisson = SingleBaseSingleLRUInput(
                    arrival_rate=base.arrival_rate,
                    mean_repair_time=values[0],
                    unit_cost=params.unit_cost,
                    max_stock_level=levels,
                    item_name=name,
                )
                table = backorder_table(poisson, raised_precision=raised_precision, decimal_values=raised_precision)
            else:
                table = negative_binomial_table(name, *values, params.unit_cost, levels)
            tables[name] = computed[key] = table
    return tables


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
    check_computable(params, raised_precision=raised_precision)
    depot = depot_table(params, raised_precision=raised_precision)
    return _fixed_depot_solutions(params, depot, depot_stock, raised_precision=raised_precision)


def restricted_curves(params: DepotMultiBaseSingleLRUInput, *, raised_precision: bool = False) -> Iterator[pd.DataFrame]:
    """`fixed_depot_solutions` for depot stock 0, 1, ..., s^max, in turn."""
    check_computable(params, raised_precision=raised_precision)
    depot = depot_table(params, raised_precision=raised_precision)
    for depot_stock in range(max_total_stock(params) + 1):
        yield _fixed_depot_solutions(params, depot, depot_stock, raised_precision=raised_precision)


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
    asked, with `availability` when `number_of_systems` is given: the
    expected share of the whole fleet that is up (`systems_down`);
    `ValueError` before anything is computed if the input cannot be
    (`check_computable`)."""
    check_computable(params, raised_precision=raised_precision)
    table = efficient_curve(restricted_curves(params, raised_precision=raised_precision))
    if params.number_of_systems is None:
        return table
    return insert_availability(table, _fleet(params, table, raised_precision=raised_precision)["availability"])


def systems_down(
    params: DepotMultiBaseSingleLRUInput, table: pd.DataFrame, *, raised_precision: bool = False
) -> pd.Series:
    """E[min(B, N)] at each row of an efficient-curve `table`, B the bases'
    backorders added up and N = `number_of_systems`, the whole fleet: each
    base's backorders from the distribution its pipeline is taken as at
    the row's depot stock (`base_pipelines`), the bases taken as independent
    (`fleet_systems`; at raised precision `decimal_fleet_systems_down`, from
    `base_tables` up to the largest base stock there): this package's
    assumption, as the approximation gives no joint distribution of the
    bases; for two positively quadrant dependent bases it understates the
    share up against the same marginals joined as they are. In the
    arithmetic of the run (`Decimal`s at raised precision)."""
    return _fleet(params, table, raised_precision=raised_precision)["systems_down"]


def _fleet(params: DepotMultiBaseSingleLRUInput, table: pd.DataFrame, *, raised_precision: bool) -> pd.DataFrame:
    """`systems_down` and the `availability` it gives, at each row of `table`."""
    fleet = params.number_of_systems
    depot = depot_table(params, raised_precision=raised_precision)
    columns = [f"stock_level_{base.base_name}" for base in params.bases]
    number = Decimal if raised_precision else float
    parts = []
    for depot_stock, rows in table.groupby(DEPOT_STOCK, sort=False):
        depot_ebo = depot.loc[depot_stock, "expected_backorders"]
        depot_vbo = depot.loc[depot_stock, "backorder_variance"]
        pipelines = base_pipelines(params, int(depot_stock), depot_ebo, depot_vbo)
        distributions = {
            base.base_name: pipeline_distribution(base.arrival_rate, pipelines[base.base_name], number)
            for base in params.bases
        }
        if raised_precision:
            levels = int(rows[columns].to_numpy().max())
            tables = base_tables(params, int(depot_stock), depot_ebo, depot_vbo, raised_precision=True, levels=levels)
            with localcontext(decimal_context()):
                down = pd.Series(decimal_fleet_systems_down(tables, rows, fleet, distributions), dtype=object)
                up = share_up_availability(down, fleet).astype(float)
        else:
            down, up = fleet_systems(distributions, rows, fleet)
        parts.append(pd.DataFrame({"systems_down": down, "availability": up}).set_index(rows.index))
    return pd.concat(parts).loc[table.index]


def basket_for_availability_targets(table: pd.DataFrame, availability_targets: list[float]) -> pd.DataFrame:
    """Model 1's function of the same name on the efficient-curve table,
    with its `stock_level` column renamed to `total_stock`: the cheapest
    total stock whose best split meets each target. Model 3 has a stock
    level per location instead (`stock_level_depot`, `stock_level_<base>`)."""
    baskets = _basket_for_availability_targets(table, availability_targets)
    return baskets.rename(columns={"stock_level": "total_stock"})
