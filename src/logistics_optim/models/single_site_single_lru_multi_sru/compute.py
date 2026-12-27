"""Model 4: the SRUs' pipelines, the efficient SRU solutions, the LRU's
pipeline for each of them, and the efficient curve.

Reference: Svanberg, Section 4, equations (4.1)-(4.9) and the heuristic for
the efficient curve.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from decimal import localcontext
from fractions import Fraction

import numpy as np
import pandas as pd

from ...availability import (
    availability_findings,
    expected_backorders_beyond,
    insert_availability,
    pooled_item_checks,
    share_up_availability,
    systems_down_from_backorders,
)
from ...checks import Check, out_of_range
from ...input_paths import PATHS_AGREE_WITHIN
from ...negative_binomial import (
    decimal_log_negative_binomial,
    decimal_probabilities_beyond,
)
from ...pipeline_start import (
    ItemStart,
    PipelineStart,
    after_start,
    pay_for_start,
    start_checks,
    starting_stocks,
)
from ...precision import (
    check_pipelines_computable,
    decimal_context,
    pipeline_precision_checks,
    rounded_sum,
    rounding_checks,
)
from ...tails import levels_beyond, negative_binomial_backorder_moments, share_up
from ..depot_multi_site_single_lru.compute import (
    COST_CAP_TOLERANCE,
    empty_pipeline_table,
    least_backorders,
    most_relative_excess,
    most_variance_excess,
    negative_binomial_table,
    southwest_boundary,
    variance_below_mean,
)
from ..single_site_multi_lru.compute import (
    allocation_steps,
    allocation_work,
    efficient_solutions,
    least_levels,
    sum_over_states,
)
from ..single_site_single_lru.compute import (
    AVAILABILITY_ROW_WORK,
    CONTINUED_ROW_WORK,
    DECIMAL_TABLE_ROW_WORK,
    LEVEL_BEYOND_WORK,
    SUMMED_ROW_WORK,
    TABLE_WORK,
    as_work,
    backorder_table,
    backorder_tables,
    basket_for_target,  # noqa: F401 - re-exported, generic over table shape
    finite_or_inf,
    table_work,
)
from ..single_site_single_lru.compute import (
    basket_for_availability_targets as _basket_for_availability_targets,
)
from ..single_site_single_lru.schema import SingleSiteSingleLRUInput
from .schema import SingleSiteSingleLRUMultiSRUInput

# not used in this module, but can be imported from it
# isort: off
from ...availability import pooled_units_checks  # noqa: F401
# isort: on


def lru_stock_column(params: SingleSiteSingleLRUMultiSRUInput) -> str:
    return f"stock_level_{params.item_name}"


def _tolerance(params: SingleSiteSingleLRUMultiSRUInput, unit_price: float) -> float:
    # COST_CAP_TOLERANCE spares of the cheapest kind, in spares of this one
    cheapest = min(params.unit_price, *(sru.unit_price for sru in params.srus))
    return COST_CAP_TOLERANCE * cheapest / unit_price


def max_sru_stock(params: SingleSiteSingleLRUMultiSRUInput) -> dict[str, int]:
    """Each SRU's s_i^max: the most spares of it alone that cost at most
    `cost_cap`, allowing `COST_CAP_TOLERANCE` spares of the cheapest kind.
    From least stocks it is the most that can be bought above them."""
    allowance = COST_CAP_TOLERANCE * min(params.unit_price, *(sru.unit_price for sru in params.srus))
    return {
        sru.sru_name: math.floor(params.cost_cap / sru.unit_price + allowance / sru.unit_price) for sru in params.srus
    }


def lru_spares_within(params: SingleSiteSingleLRUMultiSRUInput, sru_cost: float) -> int:
    """The most spare LRUs that `cost_cap` still pays for after `sru_cost`
    spent on SRUs, with the same tolerance; negative when `sru_cost` alone
    is over the cap."""
    return math.floor((params.cost_cap - sru_cost) / params.unit_price + _tolerance(params, params.unit_price))


def pipeline_start(params: SingleSiteSingleLRUMultiSRUInput) -> PipelineStart:
    """Where the curve starts (`logistics_optim.pipeline_start`), by the
    LRU's and the SRUs' names: the LRU's pipeline is the units being
    repaired, with no wait for an SRU."""
    means = {params.item_name: lru_demand_rate(params) * params.repair_turnaround_time_sru_in_stock} | {
        sru.sru_name: sru.demand_rate * sru.repair_turnaround_time for sru in params.srus
    }
    prices = {params.item_name: params.unit_price} | {sru.sru_name: sru.unit_price for sru in params.srus}
    return starting_stocks(
        [ItemStart(params.item_name, on=params.start_at_pipeline_mean, means=means, unit_prices=prices)],
        params.cost_cap,
    )


def table_rows(params: SingleSiteSingleLRUMultiSRUInput, *, raised_precision: bool = False) -> int:
    """The most rows `analytic_efficient_curve` can have, known without
    computing it: the k-th efficient SRU solution costs at least k times
    the cheapest SRU, which bounds the LRU stocks its curve can have. With
    `start_at_pipeline_mean`, of what is bought above the start."""
    params, *_ = after_start(params, pipeline_start(params))
    cheapest = min(sru.unit_price for sru in params.srus)
    steps = min(
        sum(max_sru_stock(params).values()),
        math.floor(params.cost_cap / cheapest + _tolerance(params, cheapest)),
    )
    # in exact rationals: the terms can be far beyond the range of a double
    first = (
        Fraction(params.cost_cap) / Fraction(params.unit_price) + Fraction(_tolerance(params, params.unit_price)) + 1
    )
    decrease = Fraction(cheapest) / Fraction(params.unit_price)
    return math.ceil((steps + 1) * first - decrease * steps * (steps + 1) / 2)


# In the unit of Model 1's `work`: the work of one SRU solution's curve beyond
# the LRU's table, and more per SRU (a column of it, the solution's stock);
# of each SRU within one step of Step 1 beyond Model 2's allocation (its EBO_i
# and VBO_i looked up and summed, its cost); and of one point of the efficient
# curve (sorted, then judged against the hull), and more per SRU column.
CURVE_WORK = 400.0
CURVE_SRU_WORK = 40.0
STEP_SRU_WORK = 15.0
POINT_WORK = 3.0
POINT_SRU_WORK = 0.5
# and of a run however small
RUN_WORK = 3000.0
# and of one curve's availability beyond its rows (Model 1's `AVAILABILITY_ROW_WORK`)
AVAILABILITY_CURVE_WORK = 100.0


def _least_lru_and_srus(
    params: SingleSiteSingleLRUMultiSRUInput, least_stocks: Mapping[str, int] | None
) -> tuple[int, dict[str, int]]:
    """The LRU's least stock, and the SRUs' by name."""
    least = least_levels(least_stocks, [params.item_name, *(sru.sru_name for sru in params.srus)])
    return least.pop(params.item_name), least


def _least_sru_stocks(params: SingleSiteSingleLRUMultiSRUInput, least_stocks: Mapping[str, int] | None) -> dict[str, int]:
    return least_levels(least_stocks, [sru.sru_name for sru in params.srus])


def step_1_work(
    params: SingleSiteSingleLRUMultiSRUInput, *, in_decimal: bool, least_stocks: Mapping[str, int] | None = None
) -> float:
    """An upper bound on the work of `sru_steps(params,
    sru_tables(params))`: Model 1's table for each SRU up to s_i^max + 1
    above its stock in `least_stocks`, and Model 2's allocation over them
    for at most `allocation_steps` steps, each also summing every SRU's
    EBO_i and VBO_i."""
    prices, levels = sru_levels(params)
    held = [as_work(stock) for stock in _least_sru_stocks(params, least_stocks).values()]
    steps = allocation_steps(prices, levels, params.cost_cap)
    means = [sru.demand_rate * sru.repair_turnaround_time for sru in params.srus]
    return (
        sum(
            table_work(level + 1 + least, mean, in_decimal=in_decimal)
            for level, least, mean in zip(levels, held, means, strict=True)
        )
        + allocation_work(steps, len(levels), in_decimal=in_decimal)
        + steps * STEP_SRU_WORK * len(levels)
    )


def sru_levels(params: SingleSiteSingleLRUMultiSRUInput) -> tuple[list[float], list[float]]:
    """The SRUs' prices, and the stock levels their tables hold past the first the allocation takes."""
    return [sru.unit_price for sru in params.srus], [as_work(level + 1) for level in max_sru_stock(params).values()]


def lru_pipeline_bounds(
    params: SingleSiteSingleLRUMultiSRUInput, *, least_stocks: Mapping[str, int] | None = None
) -> tuple[float, float]:
    """At most the least mean the LRU's pipeline can have at any SRU stock
    the cap allows above the SRUs' `least_stocks`, and at least its largest variance-to-mean ratio: 1 +
    sum_i (VBO_i - EBO_i) / (lambda_0 T_0 + sum_i EBO_i) by (4.3)-(4.4),
    each SRU's bounded as Model 3 bounds its depot's."""
    held, stocks = _least_sru_stocks(params, least_stocks), max_sru_stock(params)
    srus = [
        (sru.demand_rate * sru.repair_turnaround_time, as_work(held[sru.sru_name] + stocks[sru.sru_name]))
        for sru in params.srus
    ]
    least = lru_demand_rate(params) * params.repair_turnaround_time_sru_in_stock + sum(least_backorders(*sru) for sru in srus)
    if params.approximation == "metric":
        return least, 1.0
    most = max(most_relative_excess(mean) for mean, _ in srus)
    if least > 0:
        most = min(most, sum(most_variance_excess(*sru) for sru in srus) / least)
    return least, 1 + most


def work(params: SingleSiteSingleLRUMultiSRUInput, *, raised_precision: bool = False) -> float:
    """An upper bound, up to the constants measured for it, on the
    elementary steps `analytic_efficient_curve(params,
    raised_precision=raised_precision)` takes, known without running it:
    `step_1_work`, then for each SRU solution `CURVE_WORK`, the LRU's table
    for the spares the rest of the cap buys, at most B / c_0 + 2 rows with
    B left and in doubles the levels beyond them it reads, and each row a
    point of the efficient curve; with `number_of_systems` N, the levels N
    above the table's rows, in decimals every level up to them, and each
    row's availability. Model 2's `sum_over_states` bounds the sum over the
    SRU solutions. With `start_at_pipeline_mean`, the cap is what the start
    leaves of it, and every table also has the rows below the start."""
    params, least_stocks, _ = after_start(params, pipeline_start(params))
    lru_start, sru_starts = _least_lru_and_srus(params, least_stocks)
    srus = len(params.srus)
    point = POINT_WORK + POINT_SRU_WORK * srus
    if raised_precision:
        row, beyond = DECIMAL_TABLE_ROW_WORK + point, 0.0
        continued = as_work(params.number_of_systems or 0) * CONTINUED_ROW_WORK
    else:
        row = SUMMED_ROW_WORK + point
        most_rows = params.cost_cap / params.unit_price + 2 + lru_start
        mean = pipeline_means(params)[params.item_name]
        least, ratio = lru_pipeline_bounds(params, least_stocks=sru_starts)
        beyond = levels_beyond(mean, ratio, most_rows, least_mean=least) * LEVEL_BEYOND_WORK
        reached = most_rows + as_work(params.number_of_systems or 0)
        continued = levels_beyond(mean, ratio, reached, least_mean=least, from_zero=False) * LEVEL_BEYOND_WORK
    if params.number_of_systems:
        # and each row's availability, from a level N above it in doubles
        row += AVAILABILITY_ROW_WORK[raised_precision] + (0.0 if raised_precision else SUMMED_ROW_WORK)
        beyond += AVAILABILITY_CURVE_WORK + continued
    curve = CURVE_WORK + TABLE_WORK + CURVE_SRU_WORK * srus + beyond + (2 + lru_start) * row
    prices, levels = sru_levels(params)
    return finite_or_inf(
        RUN_WORK
        + step_1_work(params, in_decimal=raised_precision, least_stocks=sru_starts)
        + sum_over_states(prices, levels, params.cost_cap, (curve, row / params.unit_price, 0.0))
    )


def lru_demand_rate(params: SingleSiteSingleLRUMultiSRUInput) -> float:
    """lambda_0: the SRUs' demand rates added up, infinite beyond a double."""
    return rounded_sum([sru.demand_rate for sru in params.srus])


def pipeline_means(params: SingleSiteSingleLRUMultiSRUInput) -> dict[str, float]:
    """The largest mean of each pipeline the computation tabulates: the
    LRU's with no SRU stock (4.7), and each SRU's."""
    srus = {sru.sru_name: sru.demand_rate * sru.repair_turnaround_time for sru in params.srus}
    return {params.item_name: lru_demand_rate(params) * params.repair_turnaround_time_sru_in_stock + sum(srus.values())} | srus


def check_computable(params: SingleSiteSingleLRUMultiSRUInput, *, raised_precision: bool = False) -> None:
    """`ValueError` if no table can be computed for this input: some
    pipeline's mean is not a finite double or, with `raised_precision`, is
    beyond what `DECIMAL_DIGITS`-digit arithmetic resolves
    (`check_pipelines_computable`)."""
    check_pipelines_computable(pipeline_means(params), raised_precision=raised_precision)


def raised_precision_needed(params: SingleSiteSingleLRUMultiSRUInput, *, raised_precision: bool = False) -> bool:
    """Whether the computation runs in `DECIMAL_DIGITS`-digit arithmetic:
    only when asked, as in Model 3."""
    return raised_precision


def precompute(
    raw: object, params: SingleSiteSingleLRUMultiSRUInput, *, raised_precision: bool = False
) -> list[Check]:
    """How this input's table will be computed, as a record: the LRU's and
    the SRUs' input paths, the start at the pipelines' means
    (`start_checks`), the arithmetic and the LRU's pipeline distribution. `ValueError` if it cannot be computed at all
    (`check_computable`)."""
    check_computable(params, raised_precision=raised_precision)
    start = pipeline_start(params)
    return [
        *_path_checks(raw, params),
        *pooled_item_checks(raw, params),
        *start_checks(start, params.item_name),
        *pipeline_precision_checks(
            pipeline_means(params),
            raised_precision=raised_precision,
            started=bool(start.on),
            computed="The SRUs' and the LRU's recursions and the SRUs' totals",
        ),
        _approximation_check(params),
    ]


def _path_checks(raw: object, params: SingleSiteSingleLRUMultiSRUInput) -> list[Check]:
    items = getattr(raw, "items", [])
    if not items:
        return []
    (item,) = items
    lru_rate = item.demand_rate_per_day()
    checks = item.as_model_1().path_checks() if lru_rate is not None else []
    checks += [check for sru in raw.srus for check in sru.path_checks(lru_rate)]
    total = lru_demand_rate(params)
    if lru_rate is not None and abs(total - lru_rate) > PATHS_AGREE_WITHIN * lru_rate:
        checks.append(
            Check(
                "precompute",
                params.item_name,
                f"The SRUs' demand rates add up to {total:g} per day, more than {PATHS_AGREE_WITHIN:.0%} away from "
                f"the LRU's own {lru_rate:g}; the model has every removed LRU need exactly one of its SRUs replaced.",
                "The SRUs' sum is used as the LRU's demand rate; check the SRUs' rates or shares.",
                "warning",
            )
        )
    return checks


def _approximation_check(params: SingleSiteSingleLRUMultiSRUInput) -> Check:
    if params.approximation == "metric":
        decision = "The number of LRUs in repair is taken as Poisson (METRIC)."
    else:
        decision = (
            "The number of LRUs in repair is taken as negative binomial with its mean and variance when any SRU "
            "is stocked, and as Poisson when none is (VARI-METRIC)."
        )
    return Check("precompute", params.item_name, f"The approximation is {params.approximation}.", decision, "info")


def postcheck(
    params: SingleSiteSingleLRUMultiSRUInput, table: pd.DataFrame, *, raised_precision: bool = False
) -> list[Check]:
    """What the computed table shows that its reader has to know: values
    below zero, expected backorders that go up with the LRU stock on one
    SRU solution's curve, the SRUs' backorder variance below their mean
    where an SRU is stocked, the rows where the LRU's pipeline was taken as
    empty, and an `availability` that is not
    what it has to be (`availability_findings`), with what would remove
    them."""
    findings = out_of_range(
        table,
        {
            "expected_backorders": (0.0, None),
            "sru_expected_backorders": (0.0, None),
            "sru_backorder_variance": (0.0, None),
        },
    )
    lru_stock = lru_stock_column(params)
    by_curve = table.sort_values(["sru_step", lru_stock], kind="stable")
    rises = by_curve.groupby("sru_step")["expected_backorders"].diff() > 0
    if rises.any():
        first = by_curve.loc[rises[rises].index[0]]
        findings.append(
            f"expected_backorders goes up with the LRU stock in {int(rises.sum())} of {len(table)} rows, the first "
            f"at SRU solution {int(first['sru_step'])} and LRU stock {int(first[lru_stock])}."
        )
    sru_stocked = table[[f"stock_level_{sru.sru_name}" for sru in params.srus]].gt(0).any(axis=1)
    if params.approximation == "vari-metric":
        under = sru_stocked & variance_below_mean(table["sru_backorder_variance"], table["sru_expected_backorders"])
        if under.any():
            findings.append(
                f"sru_backorder_variance is below sru_expected_backorders in {int(under.sum())} of "
                f"{len(table)} rows where an SRU is stocked, the first at solution {under.idxmax()}, although "
                "the source has it above there; at those SRU stocks the LRU's pipeline was taken as Poisson, the "
                "limit of the negative binomial as its variance approaches its mean."
            )
    empty = table["lru_distribution"] == "empty"
    empty_rows = []
    if empty.any():
        empty_rows.append(
            f"The LRU's pipeline mean is not above zero in {int(empty.sum())} of {len(table)} rows, the first at "
            f"solution {empty.idxmax()}; with no LRU repair time the pipeline was taken as empty there, although "
            "it holds a small positive number of units."
        )
    if params.number_of_systems:
        findings += availability_findings(table, params.number_of_systems)
    return rounding_checks(
        findings,
        table,
        in_decimal=raised_precision,
        empty=empty_rows,
        existing_quantity=bool(pipeline_start(params).on),
    )


def sru_tables(
    params: SingleSiteSingleLRUMultiSRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> dict[str, pd.DataFrame]:
    """Model 1's `backorder_table` for each SRU's Poisson pipeline (mean
    lambda_i T_i), for its stock 0..s_i^max + 1: EBO_i and VBO_i. The row
    past what the cap allows lets the marginal allocation take the step
    that crosses the cap, as the source does, rather than skip to a cheaper
    SRU. With `least_stocks`, by SRU name, s_i^max is counted from the
    SRU's. At raised precision they hold `Decimal` values."""
    least = _least_sru_stocks(params, least_stocks)
    levels = max_sru_stock(params)
    inputs = [
        SingleSiteSingleLRUInput(
            demand_rate=sru.demand_rate,
            repair_turnaround_time=sru.repair_turnaround_time,
            unit_price=sru.unit_price,
            max_stock_level=least[sru.sru_name] + levels[sru.sru_name] + 1,
            item_name=sru.sru_name,
        )
        for sru in params.srus
    ]
    tables = backorder_tables(inputs, raised_precision=raised_precision, decimal_values=raised_precision)
    return {sru.sru_name: table for sru, table in zip(params.srus, tables, strict=True)}


def sru_steps(
    params: SingleSiteSingleLRUMultiSRUInput,
    tables: dict[str, pd.DataFrame],
    *,
    least_stocks: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Model 2's marginal allocation over the SRU tables, kept while
    c^T s^(k) is within the cap (the step that crosses it ends the source's
    sequence and is dropped), with (4.1)'s and (4.2)'s sums in the
    tables' arithmetic (an `object` column at raised precision). From
    `least_stocks`, by SRU name, the costs count the spares above them."""
    least = _least_sru_stocks(params, least_stocks)
    steps = efficient_solutions(tables, params.cost_cap, least_stocks=least)
    stock = steps[[f"stock_level_{name}" for name in tables]].to_numpy()
    bought = (stock - np.array(list(least.values()))).tolist()
    costs = [math.fsum(sru.unit_price * level for sru, level in zip(params.srus, row, strict=True)) for row in bought]
    within = np.array([lru_spares_within(params, cost) >= 0 for cost in costs])
    steps, stock = steps.assign(cumulative_cost=costs)[within], stock[within]

    def added_up(column: str) -> pd.Series:
        values = [table[column].to_numpy()[stock[:, i]] for i, table in enumerate(tables.values())]
        return pd.Series(list(sum(values)), index=steps.index, dtype=object)

    with localcontext(decimal_context()):
        ebo, vbo = added_up("expected_backorders"), added_up("backorder_variance")
    return (
        steps.rename(columns={"item_purchased": "sru_purchased"})
        .assign(expected_backorders=ebo, backorder_variance=vbo)
        .rename_axis("sru_step")
    )


def sru_solutions(
    params: SingleSiteSingleLRUMultiSRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """The efficient SRU solutions s^(k): Model 2's `efficient_solutions`
    on `sru_tables`, for every k with c^T s^(k) within `cost_cap`. One row
    per k (index `sru_step`): one `stock_level_<sru_name>` column per SRU,
    `sru_purchased` and `marginal_value` (Model 2's `item_purchased` and
    quotient), `cumulative_cost` (c^T s^(k)), and `expected_backorders` and
    `backorder_variance`, the SRUs' EBO_i and VBO_i added up (4.1)-(4.2).
    With `least_stocks`, by SRU name, s^(0) is those stocks, at a cost of 0,
    no solution holds less, and the costs count the spares above them."""
    check_computable(params, raised_precision=raised_precision)
    tables = sru_tables(params, raised_precision=raised_precision, least_stocks=least_stocks)
    steps = sru_steps(params, tables, least_stocks=least_stocks)
    return steps.astype({"expected_backorders": float, "backorder_variance": float})


def lru_table(
    params: SingleSiteSingleLRUMultiSRUInput,
    sru_ebo: float,
    sru_vbo: float,
    max_stock_level: int,
    *,
    sru_stocked: bool,
    raised_precision: bool = False,
) -> tuple[pd.DataFrame, str]:
    """The LRU's backorder table for its stock 0..max_stock_level, given the
    SRUs' summed EBO_i and VBO_i, and which distribution it was computed
    from. The pipeline has mean (4.3) and variance (4.4). Poisson under
    `metric`, and under `vari-metric` when no SRU is stocked (4.7): Model
    1's `backorder_table` with lambda_0 and the time mean / lambda_0.
    Negative binomial (4.8)-(4.9) under `vari-metric` when an SRU is
    stocked (`negative_binomial_table`), or its Poisson limit where the SRUs'
    variance does not come out above their mean, which (4.5)-(4.6) rule out but
    doubles give where both are next to the smallest one or the SRUs'
    pipelines are a tiny fraction of a unit. Empty (`empty_pipeline_table`) where the
    mean is not positive as a pipeline time in doubles, which only happens
    with no LRU repair time. In the arithmetic of `sru_ebo` and `sru_vbo`
    (`float`, or `Decimal` at raised precision).

    With `number_of_systems` N the table also has `availability`, after
    `expected_backorders`: the share up, 1 - E[min(B, N)] / N, with E[min(B,
    N)] = EBO_0(s_0) - EBO_0(s_0 + N) of the same distribution
    (`logistics_optim.tails.share_up`, at raised precision the recursions
    continued N stock levels past the table,
    `expected_backorders_beyond`; Model 1's own for a Poisson pipeline); 1
    for an empty pipeline. An SRU backorder
    delays a repair; it holds down no system of its own."""
    number = type(sru_ebo)
    fleet = params.number_of_systems
    with localcontext(decimal_context()):
        lam_0 = number(lru_demand_rate(params))
        in_repair = lam_0 * number(params.repair_turnaround_time_sru_in_stock)
        mean = in_repair + sru_ebo
        pipeline_time = float(mean / lam_0)
        if pipeline_time <= 0:
            table = empty_pipeline_table(params.item_name, mean, params.unit_price, max_stock_level)
            if fleet:
                insert_availability(table, pd.Series(mean * 0 + 1, index=table.index))
            return table, "empty"
        # the variance less the mean, over the mean, not formed from their sums, which would round it away
        excess = (sru_vbo - sru_ebo) / mean
        if params.approximation == "vari-metric" and sru_stocked and excess > 0:
            table = negative_binomial_table(params.item_name, mean, excess, params.unit_price, max_stock_level)
            if fleet:
                insert_availability(table, _negative_binomial_availability(table, mean, excess, fleet))
            return table, "negative binomial"
    poisson = SingleSiteSingleLRUInput(
        demand_rate=lru_demand_rate(params),
        repair_turnaround_time=pipeline_time,
        unit_price=params.unit_price,
        max_stock_level=max_stock_level,
        item_name=params.item_name,
        number_of_systems=fleet,
    )
    return backorder_table(poisson, raised_precision=raised_precision, decimal_values=raised_precision), "poisson"


def _negative_binomial_availability(table: pd.DataFrame, mean: float, excess: float, fleet: int) -> pd.Series:
    """`lru_table`'s `availability` for a negative binomial pipeline, in the
    arithmetic of its `mean` and `excess`."""
    top = len(table) - 1
    if isinstance(mean, float):
        rows = negative_binomial_backorder_moments(mean, excess, 0, top + 1)
        beyond = negative_binomial_backorder_moments(mean, excess, max(top + 1, fleet), top + 1 + fleet)
        return pd.Series(share_up(rows, beyond, fleet), index=table.index)
    last = table.iloc[-1]
    log_last = decimal_log_negative_binomial(mean, excess, top + 1)[-1]
    probabilities = decimal_probabilities_beyond(mean, excess, log_last, top, fleet)
    beyond = expected_backorders_beyond(probabilities, last["backorder_prob"], last["expected_backorders"], top, fleet)
    down = systems_down_from_backorders(table["expected_backorders"].tolist(), beyond, fleet)
    return share_up_availability(pd.Series(down, index=table.index), fleet)


def _restricted_curve(
    params: SingleSiteSingleLRUMultiSRUInput, step: int, solution: pd.Series, lru_start: int, *, raised_precision: bool
) -> pd.DataFrame:
    stock = {sru.sru_name: int(solution[f"stock_level_{sru.sru_name}"]) for sru in params.srus}
    sru_cost = solution["cumulative_cost"]
    lru, distribution = lru_table(
        params,
        solution["expected_backorders"],
        solution["backorder_variance"],
        lru_start + lru_spares_within(params, sru_cost),
        sru_stocked=any(stock.values()),
        raised_precision=raised_precision,
    )
    lru = lru.iloc[lru_start:]
    availability = {"availability": lru["availability"].astype(float).to_numpy()} if "availability" in lru else {}
    lru_stock = lru.index.to_numpy()
    return pd.DataFrame(
        {
            lru_stock_column(params): lru_stock,
            **{f"stock_level_{name}": level for name, level in stock.items()},
            "sru_step": step,
            "cumulative_cost": params.unit_price * (lru_stock - lru_start) + sru_cost,
            "expected_backorders": lru["expected_backorders"].astype(float).to_numpy(),
            **availability,
            "sru_expected_backorders": float(solution["expected_backorders"]),
            "sru_backorder_variance": float(solution["backorder_variance"]),
            "lru_distribution": distribution,
        }
    )


def restricted_curves(
    params: SingleSiteSingleLRUMultiSRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> Iterator[pd.DataFrame]:
    """For each efficient SRU solution s^(k) in turn, EBO_0(s_0, s^(k)) for
    s_0 = 0, 1, ... while the total cost is within `cost_cap`: one row per
    s_0 with the LRU's and every SRU's stock, `sru_step` (k),
    `cumulative_cost` (c_0 s_0 + c^T s^(k)), `expected_backorders`
    (EBO_0), `sru_expected_backorders` and `sru_backorder_variance` (the
    SRUs' sums, (4.1)-(4.2)) and `lru_distribution` (`lru_table`'s); with
    `number_of_systems`, also `availability` after `expected_backorders`:
    `lru_table`'s. With `least_stocks`, by the LRU's and the SRUs' names, no
    row holds less, and the costs count the spares above them."""
    check_computable(params, raised_precision=raised_precision)
    lru_start, sru_starts = _least_lru_and_srus(params, least_stocks)
    tables = sru_tables(params, raised_precision=raised_precision, least_stocks=sru_starts)
    steps = sru_steps(params, tables, least_stocks=sru_starts)
    for step, solution in steps.iterrows():
        yield _restricted_curve(params, int(step), solution, lru_start, raised_precision=raised_precision)


def efficient_curve(restricted: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """The heuristic's last step: every point of the restricted curves, in
    order of cost (and of expected backorders among equal costs; of equal
    ones, the one given first), index `solution`, and `efficient`, whether
    the point (cost, expected backorders) lies on the southwestern boundary
    of their convex hull (a vertex or on an edge: Model 3's
    `southwest_boundary`).

    Takes the tables, not the schema, so the same function runs on
    restricted curves computed any other way."""
    tables = list(restricted)
    if not tables:
        raise ValueError("restricted must hold at least one table")
    return efficient_points(pd.concat(tables, ignore_index=True))


def efficient_points(points: pd.DataFrame) -> pd.DataFrame:
    """`efficient_curve` of the restricted curves' points in one table, the
    curves one after another."""
    points = points.sort_values(["cumulative_cost", "expected_backorders"], kind="stable", ignore_index=True)
    points.index.name = "solution"
    points["efficient"] = southwest_boundary(
        points["cumulative_cost"].tolist(), points["expected_backorders"].tolist()
    )
    return points


def analytic_efficient_curve(
    params: SingleSiteSingleLRUMultiSRUInput, *, raised_precision: bool = False
) -> pd.DataFrame:
    """`efficient_curve(restricted_curves(params))`, at raised precision if
    asked, with the restricted curves' `availability` when
    `number_of_systems` is given; `ValueError` before anything is computed
    if the input cannot be (`check_computable`). With
    `start_at_pipeline_mean` from `pipeline_start`'s stocks, which its costs
    and `cost_cap` count."""
    check_computable(params, raised_precision=raised_precision)
    params, least_stocks, start_cost = after_start(params, pipeline_start(params))
    curves = restricted_curves(params, raised_precision=raised_precision, least_stocks=least_stocks)
    return pay_for_start(efficient_curve(curves), start_cost)


def basket_for_availability_targets(table: pd.DataFrame, availability_targets: list[float]) -> pd.DataFrame:
    """Model 1's function of the same name on the efficient-curve table,
    with its `stock_level` column renamed to `solution`: the cheapest
    computed solution meeting each target. Model 4 has a stock level per
    item instead (`stock_level_<item_name>`, `stock_level_<sru_name>`)."""
    baskets = _basket_for_availability_targets(table, availability_targets)
    return baskets.rename(columns={"stock_level": "solution"})
