"""Model 6: Model 3's depot and sites with lateral supply between the
sites. Expected backorders are interpolated between two bounds, the pooled
system and VARI-METRIC with no lateral supply, by the source's empirical
interpolation function.

Reference: Sherbrooke, "Multi-Echelon Inventory Systems with Lateral
Supply: A Technical Note" (LMI, 1988), Chapter 3, equations 3-1 and 3-2.
"""

from __future__ import annotations

import math
import sys

import pandas as pd

from ...availability import (
    below_zero_checks,
    in_range_check,
    insert_availability,
    pooled_item_checks,
    single_lru_availability,
)
from ...checks import Check, out_of_range
from ...pipeline_start import PipelineStart, after_start, start_checks
from ...precision import check_pipelines_computable, rounding_checks
from ..depot_multi_site_single_lru import compute as model_3
from ..depot_multi_site_single_lru.compute import (  # noqa: F401 - re-exported, generic over table shape
    basket_for_availability_targets,
    southwest_boundary,
)
from ..single_site_single_lru.compute import (
    as_work,
    backorder_table,
    basket_for_target,  # noqa: F401 - re-exported, generic over table shape
    finite_or_inf,
    table_work,
)
from ..single_site_single_lru.schema import SingleSiteSingleLRUInput
from .schema import POOLED, DepotMultiSiteSingleLRULateralInput

# not used in this module, but can be imported from it
# isort: off
from ...availability import pooled_units_checks  # noqa: F401
# isort: on

# Eq. 3-2: A = 0.279 (8/S)^0.486 (30/R)^0.127 (D/0.22)^0.356, S and R in days, D per day
REGRESSION_CONSTANT = 0.279
REGRESSION_TERMS = {
    "order_and_shipping_time": (8.0, -0.486),
    "depot_repair_and_transit_time": (30.0, -0.127),
    "site_demand": (0.22, 0.356),
}

# The ranges of the 40 depot-reparable cases the source fitted eq. 3-2 on
# (Table 4-1 and Table 4-2), in days and per day; outside them the fit is
# not known to hold
NUMBER_OF_SITES = "number of sites"
ORDER_AND_SHIPPING_TIME = "order and shipping time S (transit_time_depot_to_site), in days,"
DEPOT_REPAIR_AND_TRANSIT_TIME = "depot repair and transit time R (transit_time_site_to_depot + repair_turnaround_time), in days,"
SITE_DEMAND = "average daily demand per site D"
LATERAL_TRANSIT_TIME = "lateral transit time T, in days,"
RATE_RATIO = "largest site demand rate over the smallest"
FITTED_RANGES = {
    NUMBER_OF_SITES: (2, 20),
    ORDER_AND_SHIPPING_TIME: (8.0, 30.0),
    DEPOT_REPAIR_AND_TRANSIT_TIME: (30.0, 120.0),
    SITE_DEMAND: (0.055, 0.88),
    # T = 0 is not fitted but exact: the pooled system
    LATERAL_TRANSIT_TIME: (1.0, 8.0),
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


def pipeline_start(params: DepotMultiSiteSingleLRULateralInput) -> PipelineStart:
    """Where the curve starts: Model 3's `pipeline_start`."""
    return model_3.pipeline_start(params.as_model_3())


def max_total_stock(params: DepotMultiSiteSingleLRULateralInput) -> int:
    """Model 3's s^max: the most spares, depot and sites together, that `cost_cap` buys."""
    model, start, _ = after_start(params.as_model_3(), pipeline_start(params))
    return sum(start.values()) + model_3.max_total_stock(model)


def table_rows(params: DepotMultiSiteSingleLRULateralInput, *, raised_precision: bool = False) -> int:
    """Rows `analytic_lateral_curve` will have: Model 3's, one per total stock 0..s^max, or from its start on."""
    return model_3.table_rows(params.as_model_3())


def order_and_shipping_time(params: DepotMultiSiteSingleLRULateralInput) -> float:
    """S of eq. 3-2: the time from the depot to a site (the same for every site)."""
    return params.transit_time_depot_to_site


def depot_repair_and_transit_time(params: DepotMultiSiteSingleLRULateralInput) -> float:
    """R of eq. 3-2: Model 3's depot time T_0, transit to the depot plus repair there."""
    return model_3.depot_time(params.as_model_3())


def average_site_demand(params: DepotMultiSiteSingleLRULateralInput) -> float:
    """D of eq. 3-2: the sites' demand rates averaged over the sites."""
    return model_3.depot_demand_rate(params.as_model_3()) / len(params.sites)


def pooled_pipeline_mean(params: DepotMultiSiteSingleLRULateralInput) -> float:
    """The mean number of units in repair and resupply in the whole system:
    lambda_0 (R + S), the pooled system's Poisson mean."""
    time = depot_repair_and_transit_time(params) + order_and_shipping_time(params)
    return model_3.depot_demand_rate(params.as_model_3()) * time


def pipeline_means(params: DepotMultiSiteSingleLRULateralInput) -> dict[str, float]:
    """Model 3's `pipeline_means` and the pooled system's, the largest of them."""
    return model_3.pipeline_means(params.as_model_3()) | {POOLED: pooled_pipeline_mean(params)}


def check_computable(params: DepotMultiSiteSingleLRULateralInput, *, raised_precision: bool = False) -> None:
    """`ValueError` if no table can be computed for this input: Model 3's
    `check_computable`, then the same for the pooled system's pipeline,
    and `check_interpolation_defined`."""
    check_pipelines_computable(pipeline_means(params), raised_precision=raised_precision)
    check_interpolation_defined(params)


def raised_precision_needed(params: DepotMultiSiteSingleLRULateralInput, *, raised_precision: bool = False) -> bool:
    """Whether the computation, both bounds, runs in `DECIMAL_DIGITS`-digit
    arithmetic: only when asked, as in Model 3."""
    return raised_precision


def work(params: DepotMultiSiteSingleLRULateralInput, *, raised_precision: bool = False) -> float:
    """An upper bound, up to measured constants, on the elementary steps
    `analytic_lateral_curve` takes: Model 3's `work` for the bound without
    laterals (computed without a fleet size, so with no availability of its
    own), Model 1's `table_work` for the pooled table, and `ROW_WORK` for
    each row."""
    rows = as_work(max_total_stock(params)) + 1
    model = params.as_model_3().model_copy(update={"number_of_systems": None})
    return finite_or_inf(
        model_3.work(model, raised_precision=raised_precision)
        + table_work(rows, pooled_pipeline_mean(params), in_decimal=raised_precision)
        + rows * ROW_WORK
    )


def check_interpolation_defined(params: DepotMultiSiteSingleLRULateralInput) -> None:
    """`ValueError` if eq. 3-1 has no value for this input: at an order and
    shipping time S of 0 with a lateral transit time T above 0, where eq. 3-2
    divides by zero and T is beyond eq. 3-1's domain, T at most S. (At
    T = 0, F is 0 whatever S is.) A serious limitation of the source's
    function, not an input error."""
    if order_and_shipping_time(params) <= 0 and params.lateral_transit_time > 0:
        raise ValueError(
            "the source's interpolation is not defined at an order and shipping time (transit_time_depot_to_site) "
            "of 0 with a lateral transit time above 0: its parameter A (eq. 3-2) divides by the order and shipping "
            "time, and it is given only for a lateral transit time at most the order and shipping time"
        )


def log_interpolation_parameter(params: DepotMultiSiteSingleLRULateralInput) -> float:
    """log A, eq. 3-2: the source's regression on the order and shipping time S,
    the depot repair and transit time R (days) and the average daily demand per site D,
    in logarithms. `ValueError` at S = 0."""
    if order_and_shipping_time(params) <= 0:
        raise ValueError("eq. 3-2 is not defined at an order and shipping time (transit_time_depot_to_site) of 0")
    values = {
        "order_and_shipping_time": order_and_shipping_time(params),
        "depot_repair_and_transit_time": depot_repair_and_transit_time(params),
        "site_demand": average_site_demand(params),
    }
    # a power of a ratio far from 1 is beyond a double before the product is
    return math.log(REGRESSION_CONSTANT) + math.fsum(
        power * (math.log(values[name]) - math.log(scale)) for name, (scale, power) in REGRESSION_TERMS.items()
    )


def _exp(log_value: float) -> float:
    """exp(`log_value`), `inf` where it is beyond a double."""
    return math.exp(log_value) if log_value < math.log(sys.float_info.max) else math.inf


def interpolation_parameter(params: DepotMultiSiteSingleLRULateralInput) -> float:
    """A, eq. 3-2 (`log_interpolation_parameter`); `inf` where it is beyond
    a double. `ValueError` at S = 0."""
    return _exp(log_interpolation_parameter(params))


def interpolation_value(params: DepotMultiSiteSingleLRULateralInput) -> float:
    """F = 1 - exp(-A T), eq. 3-1: the share of the gap between the bounds
    that is left with lateral transit time T, with A T as log A + log T. 0 at
    T = 0, the pooled system, whatever A is."""
    if params.lateral_transit_time == 0:
        return 0.0
    check_interpolation_defined(params)
    return -math.expm1(-_exp(log_interpolation_parameter(params) + math.log(params.lateral_transit_time)))


def pooled_table(params: DepotMultiSiteSingleLRULateralInput, *, raised_precision: bool = False) -> pd.DataFrame:
    """The lower bound: Model 1's `backorder_table` for the whole system as
    one site, all its stock in one place and a Poisson pipeline of mean
    lambda_0 (R + S), for stock 0..s^max."""
    pooled = SingleSiteSingleLRUInput(
        demand_rate=model_3.depot_demand_rate(params.as_model_3()),
        repair_turnaround_time=depot_repair_and_transit_time(params) + order_and_shipping_time(params),
        unit_price=params.unit_price,
        max_stock_level=max_total_stock(params),
        item_name=POOLED,
    )
    return backorder_table(pooled, raised_precision=raised_precision)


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


def analytic_lateral_curve(
    params: DepotMultiSiteSingleLRULateralInput, *, raised_precision: bool = False
) -> pd.DataFrame:
    """`lateral_curve` of Model 3's `analytic_efficient_curve` (under
    VARI-METRIC), `pooled_table` and `interpolation_value`, with
    `availability` after `expected_backorders` when `number_of_systems` is
    given (`single_lru_availability` of the expected backorders under
    lateral supply: one LRU per system, as in Model 3); both bounds at
    raised precision if asked. `ValueError` before anything is
    computed if the input cannot be (`check_computable`)."""
    check_computable(params, raised_precision=raised_precision)
    # Model 3's availability would be of the bound without laterals
    model = params.as_model_3().model_copy(update={"number_of_systems": None})
    curve = model_3.analytic_efficient_curve(model, raised_precision=raised_precision)
    table = lateral_curve(curve, pooled_table(params, raised_precision=raised_precision), interpolation_value(params))
    if params.number_of_systems is None:
        return table
    return insert_availability(table, single_lru_availability(table["expected_backorders"], params.number_of_systems))


def split_expected_backorders(
    params: DepotMultiSiteSingleLRULateralInput, depot_stock: int, site_stocks: dict[str, int]
) -> pd.Series:
    """For one given split of the stock (as the source's tables give it),
    the two bounds, F and the expected backorders under lateral supply."""
    total = depot_stock + sum(site_stocks.values())
    fitted = params.model_copy(update={"cost_cap": params.unit_price * total})
    check_computable(fitted)
    model = fitted.as_model_3()
    depot = model_3.depot_table(model)
    ebo, vbo = depot.loc[depot_stock, ["expected_backorders", "backorder_variance"]]
    tables = model_3.site_tables(model, depot_stock, ebo, vbo)
    upper = float(sum(tables[site.site_name].loc[site_stocks[site.site_name], "expected_backorders"] for site in params.sites))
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


def precompute(
    raw: object, params: DepotMultiSiteSingleLRULateralInput, *, raised_precision: bool = False
) -> list[Check]:
    """How this input's table will be computed, as a record: the sites'
    input paths, the start at the pipelines' means (`start_checks`), the
    arithmetic, the bounds, the interpolation and each input outside the
    range the source fitted it on (a `warning`: the fit is not known to hold
    there). `ValueError` if it cannot be computed at all
    (`check_computable`)."""
    check_computable(params, raised_precision=raised_precision)
    paths = [check for site in getattr(raw, "sites", []) for check in site.path_checks()]
    start = pipeline_start(params)
    precision = model_3.precision_checks(
        pipeline_means(params), raised_precision=raised_precision, started=bool(start.on)
    )
    return [
        *paths,
        *pooled_item_checks(raw, params),
        *start_checks(start, params.item_name),
        *precision,
        _bounds_check(),
        _interpolation_check(params),
        *_range_checks(params, started=bool(start.on)),
    ]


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


def _interpolation_check(params: DepotMultiSiteSingleLRULateralInput) -> Check:
    if params.lateral_transit_time == 0:
        return Check(
            "precompute",
            "all",
            "The lateral transit time T is 0, so F = 0 (eq. 3-1) whatever A is.",
            "expected_backorders = expected_backorders_pooled at every row: the sites act as one.",
            "info",
        )
    return Check(
        "precompute",
        "all",
        f"S = {order_and_shipping_time(params):g} days, R = {depot_repair_and_transit_time(params):g} days and "
        f"D = {average_site_demand(params):g} a day give A = {interpolation_parameter(params):.4g} (eq. 3-2), and "
        f"T = {params.lateral_transit_time:g} days gives F = {interpolation_value(params):.4g} (eq. 3-1).",
        "expected_backorders = expected_backorders_pooled + F (expected_backorders_without_laterals - "
        "expected_backorders_pooled) at every row.",
        "info",
    )


def _input_values(params: DepotMultiSiteSingleLRULateralInput) -> dict[str, float]:
    rates = [site.demand_rate for site in params.sites]
    return {
        NUMBER_OF_SITES: len(params.sites),
        ORDER_AND_SHIPPING_TIME: order_and_shipping_time(params),
        DEPOT_REPAIR_AND_TRANSIT_TIME: depot_repair_and_transit_time(params),
        SITE_DEMAND: average_site_demand(params),
        LATERAL_TRANSIT_TIME: params.lateral_transit_time,
        RATE_RATIO: max(rates) / min(rates),
    }


def _range_checks(params: DepotMultiSiteSingleLRULateralInput, *, started: bool) -> list[Check]:
    low, high = FITTED_STOCK_OVER_PIPELINE
    stock = Check(
        "precompute",
        "all",
        f"The source's cases had total stock between {low:g} and {high:g} times the system's pipeline, "
        f"here {pooled_pipeline_mean(params):g} units.",
        f"Every total stock{' from the start on' if started else ''} is computed. Outside that range the two bounds "
        "approach each other (equal at no stock, both near zero at much stock), and the source found lateral supply of "
        "little use there.",
        "info",
    )
    decision = (
        "The source's interpolation is applied as given. Its accuracy is known only on the cases it was fitted "
        "on, so these results may be less accurate."
    )
    if params.lateral_transit_time == 0:
        # F = 0 by the function's form, so the fitted A does not enter
        return [stock]
    checks = []
    for name, value in _input_values(params).items():
        fitted_low, fitted_high = FITTED_RANGES[name]
        if name == LATERAL_TRANSIT_TIME and value == 0:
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
    if params.lateral_transit_time > order_and_shipping_time(params):
        checks.append(
            Check(
                "precompute",
                "interpolation",
                f"The lateral transit time T, {params.lateral_transit_time:g} days, is longer than the order and "
                f"shipping time S, {order_and_shipping_time(params):g} days; the source restricts eq. 3-1 to T at most S.",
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
    params: DepotMultiSiteSingleLRULateralInput, table: pd.DataFrame, *, raised_precision: bool = False
) -> list[Check]:
    """What the computed table shows that its reader has to know: Model 3's
    findings on the bound without laterals, the two other columns of
    expected backorders below zero or going up, and rows where the lower
    bound is above the upper one; and an availability below zero
    (`below_zero_checks`)."""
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
    empty = model_3.empty_findings(model, table)
    started = bool(pipeline_start(params).on)
    checks = rounding_checks(findings, table, in_decimal=raised_precision, empty=empty, existing_quantity=started)
    checks += below_zero_checks(table, "all")
    upper = table["expected_backorders_without_laterals"].astype(float)
    lower = table["expected_backorders_pooled"].astype(float)
    rounding = ROUNDING_ULPS * sys.float_info.epsilon * pooled_pipeline_mean(params)
    reversed_ = lower - upper > BOUND_TOLERANCE * lower.abs() + rounding
    if reversed_.any():
        if params.lateral_transit_time == 0:
            decision = (
                "With no lateral transit time the sites act as one, and expected_backorders is "
                "expected_backorders_pooled, the model's answer, not an interpolation; it is the bound without "
                "laterals, VARI-METRIC, that came out below it."
            )
        else:
            decision = (
                "The interpolation is applied as given there, so expected_backorders lies between the two values, "
                "not between bounds of the true value. This happens mostly with a short order and shipping time, below the "
                "range the interpolation was fitted on; read expected_backorders_without_laterals there instead: Model 3's "
                "result for the same stock, with no lateral supply and no fitted function."
            )
        reversal = Check(
            "postcheck",
            "all",
            f"expected_backorders_pooled is above expected_backorders_without_laterals in {int(reversed_.sum())} "
            f"of {len(table)} rows, the first at total stock {reversed_.idxmax()}: VARI-METRIC, an "
            "approximation, comes out below the bound the source takes it to be above.",
            decision,
            "warning",
        )
        in_range = in_range_check(table, "all")
        checks = [check for check in checks if check != in_range] + [reversal]
    return checks
