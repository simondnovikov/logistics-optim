"""Model 6: Model 3's depot and bases with lateral supply between the
bases. Expected backorders are interpolated between two bounds, the pooled
system and VARI-METRIC with no lateral supply, by the source's empirical
interpolation function.

Reference: Sherbrooke, "Multi-Echelon Inventory Systems with Lateral
Supply: A Technical Note" (LMI, 1988), Chapter 3, equations 3-1 and 3-2.
"""

from __future__ import annotations

import math
import sys
from decimal import Decimal

import pandas as pd

from ...checks import Check, out_of_range
from ..depot_multi_base_single_lru import compute as model_3
from ..depot_multi_base_single_lru.compute import southwest_boundary
from ..single_base_single_lru.compute import (
    DECIMAL_DIGITS,
    RAISED_PRECISION_ABOVE,
    as_work,
    backorder_table,
    basket_for_target,  # noqa: F401 - re-exported, generic over table shape
    decimal_context,
    finite_or_inf,
    table_work,
)
from ..single_base_single_lru.schema import SingleBaseSingleLRUInput
from .schema import DepotMultiBaseSingleLRULateralInput

# the label of the pooled system's pipeline in the checks
POOLED = "pooled system"

# Eq. 3-2: A = 0.279 (8/S)^0.486 (30/R)^0.127 (D/0.22)^0.356, S and R in days, D per day
REGRESSION_CONSTANT = 0.279
REGRESSION_TERMS = {
    "order_and_ship_time": (8.0, -0.486),
    "depot_repair_time": (30.0, -0.127),
    "base_demand": (0.22, 0.356),
}

# The ranges of the 40 depot-reparable cases the source fitted eq. 3-2 on
# (Table 4-1 and Table 4-2), in days and per day; outside them the fit is
# not known to hold
NUMBER_OF_BASES = "number of bases"
ORDER_AND_SHIP_TIME = "order and ship time S (transport_time_depot_to_base), in days,"
DEPOT_REPAIR_TIME = "depot repair time R (transport_time_base_to_depot + mean_repair_time), in days,"
BASE_DEMAND = "average daily demand per base D"
LATERAL_SUPPLY_TIME = "lateral supply time T, in days,"
RATE_RATIO = "largest base arrival rate over the smallest"
FITTED_RANGES = {
    NUMBER_OF_BASES: (2, 20),
    ORDER_AND_SHIP_TIME: (8.0, 30.0),
    DEPOT_REPAIR_TIME: (30.0, 120.0),
    BASE_DEMAND: (0.055, 0.88),
    # T = 0 is not fitted but exact: the pooled system
    LATERAL_SUPPLY_TIME: (1.0, 8.0),
    RATE_RATIO: (1.0, 4.0),
}
# and of their total stock over the system's pipeline, lambda_0 (R + S)
FITTED_STOCK_OVER_PIPELINE = (0.72, 1.44)

# expected_backorders_pooled above expected_backorders_without_laterals by
# at most this share, plus this many units in the last place of the
# system's pipeline (where both recursions start), is rounding: at no stock
# the two are the same number, and near zero both carry residue
BOUND_TOLERANCE = 1e-9
ROUNDING_ULPS = 64

# per row of the table: the interpolation, its bounds and the boundary, in the unit of Model 1's `work`
ROW_WORK = 3.0


def max_total_stock(params: DepotMultiBaseSingleLRULateralInput) -> int:
    """Model 3's s^max: the most spares, depot and bases together, that `cost_cap` buys."""
    return model_3.max_total_stock(params.as_model_3())


def table_rows(params: DepotMultiBaseSingleLRULateralInput, *, raised_precision: bool = False) -> int:
    """Rows `analytic_lateral_curve` will have: Model 3's, one per total stock 0..s^max."""
    return model_3.table_rows(params.as_model_3())


def order_and_ship_time(params: DepotMultiBaseSingleLRULateralInput) -> float:
    """S of eq. 3-2: the time from the depot to a base (the same for every base)."""
    return params.transport_time_depot_to_base


def depot_repair_time(params: DepotMultiBaseSingleLRULateralInput) -> float:
    """R of eq. 3-2: Model 3's depot time T_0, transport to the depot plus repair there."""
    return model_3.depot_time(params.as_model_3())


def average_base_demand(params: DepotMultiBaseSingleLRULateralInput) -> float:
    """D of eq. 3-2: the bases' arrival rates averaged over the bases."""
    return model_3.depot_arrival_rate(params.as_model_3()) / len(params.bases)


def pooled_pipeline_mean(params: DepotMultiBaseSingleLRULateralInput) -> float:
    """The mean number of units in repair and resupply in the whole system:
    lambda_0 (R + S), the pooled system's Poisson mean."""
    return model_3.depot_arrival_rate(params.as_model_3()) * (depot_repair_time(params) + order_and_ship_time(params))


def pipeline_means(params: DepotMultiBaseSingleLRULateralInput) -> dict[str, float]:
    """Model 3's `pipeline_means` and the pooled system's, the largest of them."""
    return model_3.pipeline_means(params.as_model_3()) | {POOLED: pooled_pipeline_mean(params)}


def check_computable(params: DepotMultiBaseSingleLRULateralInput) -> None:
    """`ValueError` if no table can be computed for this input: Model 3's
    `check_computable`, then the same for the pooled system's pipeline,
    and `check_interpolation_defined`."""
    model_3.check_computable(params.as_model_3())
    mean = pooled_pipeline_mean(params)
    context = decimal_context()
    if not Decimal(-mean).exp(context).is_normal(context):
        raise ValueError(
            f"{POOLED}: the mean number of units in its pipeline, {mean:g}, is beyond the range of the "
            f"recursions, which start from exp(-mean), even in {DECIMAL_DIGITS}-digit arithmetic"
        )
    check_interpolation_defined(params)


def raised_precision_needed(params: DepotMultiBaseSingleLRULateralInput, *, raised_precision: bool = False) -> bool:
    """Whether the computation, both bounds, runs in `DECIMAL_DIGITS`-digit arithmetic."""
    return raised_precision or max(pipeline_means(params).values()) > RAISED_PRECISION_ABOVE


def work(params: DepotMultiBaseSingleLRULateralInput, *, raised_precision: bool = False) -> float:
    """An upper bound, up to measured constants, on the elementary steps
    `analytic_lateral_curve` takes: Model 3's `work` for the bound without
    laterals, Model 1's `table_work` for the pooled table, and `ROW_WORK`
    for each row."""
    in_decimal = raised_precision_needed(params, raised_precision=raised_precision)
    rows = as_work(max_total_stock(params)) + 1
    return finite_or_inf(
        model_3.work(params.as_model_3(), raised_precision=in_decimal)
        + table_work(rows, in_decimal=in_decimal)
        + rows * ROW_WORK
    )


def check_interpolation_defined(params: DepotMultiBaseSingleLRULateralInput) -> None:
    """`ValueError` if eq. 3-1 has no value for this input: at an order and
    ship time S of 0 with a lateral supply time T above 0, where eq. 3-2
    divides by zero and T is beyond eq. 3-1's domain, T at most S. (At
    T = 0, F is 0 whatever S is.) A serious limitation of the source's
    function, not an input error."""
    if order_and_ship_time(params) <= 0 and params.lateral_supply_time > 0:
        raise ValueError(
            "the source's interpolation is not defined at an order and ship time (transport_time_depot_to_base) "
            "of 0 with a lateral supply time above 0: its parameter A (eq. 3-2) divides by the order and ship "
            "time, and it is given only for a lateral supply time at most the order and ship time"
        )


def interpolation_parameter(params: DepotMultiBaseSingleLRULateralInput) -> float:
    """A, eq. 3-2: the source's regression on the order and ship time S,
    the depot repair time R (days) and the average daily demand per base D;
    `inf` where it is beyond a double. `ValueError` at S = 0."""
    if order_and_ship_time(params) <= 0:
        raise ValueError("eq. 3-2 is not defined at an order and ship time (transport_time_depot_to_base) of 0")
    values = {
        "order_and_ship_time": order_and_ship_time(params),
        "depot_repair_time": depot_repair_time(params),
        "base_demand": average_base_demand(params),
    }
    # in logarithms: a power of a ratio far from 1 is beyond a double before the product is
    log_a = math.log(REGRESSION_CONSTANT) + math.fsum(
        power * (math.log(values[name]) - math.log(scale)) for name, (scale, power) in REGRESSION_TERMS.items()
    )
    return math.exp(log_a) if log_a < math.log(sys.float_info.max) else math.inf


def interpolation_value(params: DepotMultiBaseSingleLRULateralInput) -> float:
    """F = 1 - exp(-A T), eq. 3-1: the share of the gap between the bounds
    that is left with lateral supply time T. 0 at T = 0, the pooled system,
    whatever A is."""
    if params.lateral_supply_time == 0:
        return 0.0
    check_interpolation_defined(params)
    return -math.expm1(-interpolation_parameter(params) * params.lateral_supply_time)


def pooled_table(params: DepotMultiBaseSingleLRULateralInput, *, raised_precision: bool = False) -> pd.DataFrame:
    """The lower bound: Model 1's `backorder_table` for the whole system as
    one site, all its stock in one place and a Poisson pipeline of mean
    lambda_0 (R + S), for stock 0..s^max."""
    pooled = SingleBaseSingleLRUInput(
        arrival_rate=model_3.depot_arrival_rate(params.as_model_3()),
        mean_repair_time=depot_repair_time(params) + order_and_ship_time(params),
        unit_cost=params.unit_cost,
        max_stock_level=max_total_stock(params),
        item_name=POOLED,
    )
    return backorder_table(pooled, raised_precision=raised_precision_needed(params, raised_precision=raised_precision))


def lateral_curve(curve: pd.DataFrame, pooled: pd.DataFrame, interpolation: float) -> pd.DataFrame:
    """The core algorithm: Model 3's efficient curve (index `total_stock`,
    its `expected_backorders` the upper bound), with expected backorders
    under lateral supply EBO_min + F (EBO_max - EBO_min) at each row, where
    EBO_min is the `pooled` table's `expected_backorders` at the row's total
    stock, and `efficient` recomputed for them.

    Takes the tables, not the schema, so the same function runs on bounds
    computed any other way."""
    upper = curve["expected_backorders"].astype(float).to_numpy()
    lower = pooled["expected_backorders"].astype(float).reindex(curve.index.to_numpy()).to_numpy()
    lateral = lower + interpolation * (upper - lower)
    table = curve.drop(columns=["efficient"]).assign(expected_backorders=lateral)
    at = table.columns.get_loc("expected_backorders") + 1
    table.insert(at, "expected_backorders_without_laterals", upper)
    table.insert(at + 1, "expected_backorders_pooled", lower)
    table["efficient"] = southwest_boundary(table["cumulative_cost"].tolist(), lateral.tolist())
    return table


def availability(expected_backorders: pd.Series, number_of_systems: int) -> pd.Series:
    """The expected fraction of systems up: 1 - EBO / number_of_systems, one
    LRU per system, each backorder grounding a system of its own."""
    return 1 - expected_backorders / number_of_systems


def analytic_lateral_curve(
    params: DepotMultiBaseSingleLRULateralInput, *, raised_precision: bool = False
) -> pd.DataFrame:
    """`lateral_curve` of Model 3's `analytic_efficient_curve` (under
    VARI-METRIC), `pooled_table` and `interpolation_value`, with an
    `availability` column when `number_of_systems` is given; both bounds at
    raised precision if either needs it. `ValueError` before anything is
    computed if the input cannot be (`check_computable`)."""
    check_computable(params)
    raised = raised_precision_needed(params, raised_precision=raised_precision)
    curve = model_3.analytic_efficient_curve(params.as_model_3(), raised_precision=raised)
    table = lateral_curve(curve, pooled_table(params, raised_precision=raised), interpolation_value(params))
    if params.number_of_systems is not None:
        table["availability"] = availability(table["expected_backorders"], params.number_of_systems)
    return table


def split_expected_backorders(
    params: DepotMultiBaseSingleLRULateralInput, depot_stock: int, base_stocks: dict[str, int]
) -> pd.Series:
    """For one given split of the stock (as the source's tables give it),
    the two bounds, F and the expected backorders under lateral supply."""
    total = depot_stock + sum(base_stocks.values())
    fitted = params.model_copy(update={"cost_cap": params.unit_cost * total})
    check_computable(fitted)
    raised = raised_precision_needed(fitted)
    model = fitted.as_model_3()
    depot = model_3.depot_table(model, raised_precision=raised)
    ebo, vbo = depot.loc[depot_stock, ["expected_backorders", "backorder_variance"]]
    tables = model_3.base_tables(model, depot_stock, ebo, vbo, raised_precision=raised)
    upper = float(sum(tables[base.base_name].loc[base_stocks[base.base_name], "expected_backorders"] for base in params.bases))
    lower = float(pooled_table(fitted).loc[total, "expected_backorders"])
    interpolation = interpolation_value(params)
    return pd.Series(
        {
            "expected_backorders_pooled": lower,
            "expected_backorders_without_laterals": upper,
            "interpolation_value": interpolation,
            "expected_backorders": lower + interpolation * (upper - lower),
        }
    )


def basket_for_availability_targets(
    table: pd.DataFrame,
    number_of_systems: int,
    availability_targets: list[float],
) -> pd.DataFrame:
    """For each target, the cheapest row of the table whose `availability`
    (computed from `number_of_systems` when the table has none) meets it,
    one row per target, with its `total_stock`."""
    if number_of_systems <= 0:
        raise ValueError("number_of_systems must be positive")
    if not availability_targets:
        raise ValueError("provide at least one availability target")
    if "availability" not in table:
        table = table.assign(availability=availability(table["expected_backorders"], number_of_systems))
    records = []
    for target in availability_targets:
        if not 0 < target < 1:
            raise ValueError(f"availability target {target!r} must be in (0, 1)")
        meeting = table[table["availability"] >= target]
        if meeting.empty:
            raise ValueError("no stock level in the tabulated range satisfies the target(s)")
        row = meeting.iloc[0]
        records.append(
            row.to_dict()
            | {"availability_target": target, "achieved_availability": row["availability"], "total_stock": int(row.name)}
        )
    return pd.DataFrame.from_records(records).set_index("availability_target")


def precompute(
    raw: object, params: DepotMultiBaseSingleLRULateralInput, *, raised_precision: bool = False
) -> list[Check]:
    """How this input's table will be computed, as a record: the bases'
    input paths, the arithmetic, the bounds, the interpolation and each
    input outside the range the source fitted it on (a `warning`: the fit
    is not known to hold there). `ValueError` if it cannot be computed at
    all (`check_computable`)."""
    check_computable(params)
    paths = [check for base in getattr(raw, "bases", []) for check in base.path_checks()]
    bases = {base.base_name for base in params.bases}
    precision = model_3.precision_checks(pipeline_means(params), bases, raised_precision=raised_precision)
    return [*paths, *precision, _bounds_check(), _interpolation_check(params), *_range_checks(params)]


def _bounds_check() -> Check:
    return Check(
        "precompute",
        "all",
        "Expected backorders under lateral supply lie between two bounds (Sherbrooke 1988, Chapter 3).",
        "The upper bound, expected_backorders_without_laterals, is Model 3's efficient curve under VARI-METRIC; "
        "the lower, expected_backorders_pooled, is the whole system as one site holding all the stock, with a "
        "Poisson pipeline of the system's mean. Each row's split of the stock is Model 3's best one.",
        "info",
    )


def _interpolation_check(params: DepotMultiBaseSingleLRULateralInput) -> Check:
    if params.lateral_supply_time == 0:
        return Check(
            "precompute",
            "all",
            "The lateral supply time T is 0, so F = 0 (eq. 3-1) whatever A is.",
            "expected_backorders = expected_backorders_pooled at every row: the bases act as one.",
            "info",
        )
    return Check(
        "precompute",
        "all",
        f"S = {order_and_ship_time(params):g} days, R = {depot_repair_time(params):g} days and "
        f"D = {average_base_demand(params):g} a day give A = {interpolation_parameter(params):.4g} (eq. 3-2), and "
        f"T = {params.lateral_supply_time:g} days gives F = {interpolation_value(params):.4g} (eq. 3-1).",
        "expected_backorders = expected_backorders_pooled + F (expected_backorders_without_laterals - "
        "expected_backorders_pooled) at every row.",
        "info",
    )


def _input_values(params: DepotMultiBaseSingleLRULateralInput) -> dict[str, float]:
    rates = [base.arrival_rate for base in params.bases]
    return {
        NUMBER_OF_BASES: len(params.bases),
        ORDER_AND_SHIP_TIME: order_and_ship_time(params),
        DEPOT_REPAIR_TIME: depot_repair_time(params),
        BASE_DEMAND: average_base_demand(params),
        LATERAL_SUPPLY_TIME: params.lateral_supply_time,
        RATE_RATIO: max(rates) / min(rates),
    }


def _range_checks(params: DepotMultiBaseSingleLRULateralInput) -> list[Check]:
    low, high = FITTED_STOCK_OVER_PIPELINE
    stock = Check(
        "precompute",
        "all",
        f"The source's cases had total stock between {low:g} and {high:g} times the system's pipeline, "
        f"here {pooled_pipeline_mean(params):g} units.",
        "Every total stock is computed. Outside that range the two bounds approach each other (equal at no "
        "stock, both near zero at much stock), and the source found lateral supply of little use there.",
        "info",
    )
    decision = (
        "The source's interpolation is applied as given. Its accuracy is known only on the cases it was fitted "
        "on, so these results may be less accurate."
    )
    if params.lateral_supply_time == 0:
        # F = 0 by the function's form, so the fitted A does not enter
        return [stock]
    checks = []
    for name, value in _input_values(params).items():
        fitted_low, fitted_high = FITTED_RANGES[name]
        if name == LATERAL_SUPPLY_TIME and value == 0:
            continue
        if not fitted_low <= value <= fitted_high:
            checks.append(
                Check(
                    "precompute",
                    "interpolation",
                    f"The {name} is {value:g}, outside the range the source's interpolation was fitted on, "
                    f"{fitted_low:g} to {fitted_high:g}.",
                    decision,
                    "warning",
                )
            )
    if params.lateral_supply_time > order_and_ship_time(params):
        checks.append(
            Check(
                "precompute",
                "interpolation",
                f"The lateral supply time T, {params.lateral_supply_time:g} days, is longer than the order and "
                f"ship time S, {order_and_ship_time(params):g} days; the source restricts eq. 3-1 to T at most S.",
                decision,
                "warning",
            )
        )
    if not checks:
        checks.append(
            Check(
                "precompute",
                "interpolation",
                "Every input is within the range the source's interpolation was fitted on.",
                "",
                "info",
            )
        )
    return [stock, *checks]


def postcheck(
    params: DepotMultiBaseSingleLRULateralInput, table: pd.DataFrame, *, raised_precision: bool = False
) -> list[Check]:
    """What the computed table shows that its reader has to know: Model 3's
    findings on the bound without laterals, the two other columns of
    expected backorders below zero or going up, and rows where the lower
    bound is above the upper one."""
    raised = raised_precision_needed(params, raised_precision=raised_precision)
    model = params.as_model_3()
    findings = model_3.postcheck_findings(model, table, backorders="expected_backorders_without_laterals")
    findings += out_of_range(table, {"expected_backorders": (0.0, None), "expected_backorders_pooled": (0.0, None)})
    for column in ("expected_backorders", "expected_backorders_pooled"):
        rises = table[column].astype(float).diff() > 0
        if rises.any():
            findings.append(
                f"{column} goes up at {int(rises.sum())} of {len(table) - 1} total stock levels, "
                f"the first at {rises.idxmax()}."
            )
    checks = model_3.decide_postcheck(findings, model, raised_precision=raised)
    upper = table["expected_backorders_without_laterals"].astype(float)
    lower = table["expected_backorders_pooled"].astype(float)
    rounding = ROUNDING_ULPS * sys.float_info.epsilon * pooled_pipeline_mean(params)
    reversed_ = lower - upper > BOUND_TOLERANCE * lower.abs() + rounding
    if reversed_.any():
        reversal = Check(
            "postcheck",
            "all",
            f"expected_backorders_pooled is above expected_backorders_without_laterals in {int(reversed_.sum())} "
            f"of {len(table)} rows, the first at total stock {reversed_.idxmax()}: VARI-METRIC, an "
            "approximation, comes out below the bound the source takes it to be above.",
            "The interpolation is applied as given there, so expected_backorders lies between the two values, "
            "not between bounds of the true value. This happens mostly with a short order and ship time, below the "
            "range the interpolation was fitted on; read expected_backorders_without_laterals there instead: Model 3's "
            "result for the same stock, with no lateral supply and no fitted function.",
            "warning",
        )
        checks = [check for check in checks if check.level == "warning"] + [reversal]
    return checks
