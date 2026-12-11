"""Model 5: the source's three steps for the efficient curve of a depot
holding the workshop, spare LRUs and spare SRUs, and several bases holding
spare LRUs.

Reference: Svanberg, Section 5, equations (5.1)-(5.6) and Steps 1-3.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from decimal import Decimal

import numpy as np
import pandas as pd

from ...checks import Check, out_of_range
from ..depot_multi_base_single_lru.compute import (
    COST_CAP_TOLERANCE,
    empty_pipeline_table,
)
from ..depot_multi_base_single_lru.schema import DEPOT
from ..single_base_multi_lru.compute import (
    allocation_steps,
    allocation_work,
    efficient_solutions,
    saturation,
)
from ..single_base_single_lru.compute import (
    DECIMAL_DIGITS,
    DECIMAL_ROW_WORK,
    RAISED_PRECISION_ABOVE,
    TABLE_WORK,
    as_work,
    backorder_table,
    basket_for_target,  # noqa: F401 - re-exported, generic over table shape
    decimal_context,
    finite_or_inf,
)
from ..single_base_single_lru.raw_schema import PATHS_AGREE_WITHIN
from ..single_base_single_lru.schema import SingleBaseSingleLRUInput
from ..single_base_single_lru_multi_sru.compute import (
    POINT_WORK,
    basket_for_availability_targets,  # noqa: F401 - re-exported, the same table shape
    efficient_curve,
    lru_spares_within,
    max_sru_stock,
    sru_steps,
    sru_tables,
)
from ..single_base_single_lru_multi_sru.compute import (
    table_rows as _workshop_table_rows,
)
from ..single_base_single_lru_multi_sru.compute import (
    work as _workshop_work,
)
from ..single_base_single_lru_multi_sru.schema import SingleBaseSingleLRUMultiSRUInput
from .schema import DepotMultiBaseSingleLRUMultiSRUInput

DEPOT_STOCK = f"stock_level_{DEPOT}"
# table_rows computes Step 2 when Model 4's bound on its points is at most this
STEP_2_ROWS_COMPUTED = 20_000


def lru_arrival_rate(params: DepotMultiBaseSingleLRUMultiSRUInput) -> float:
    """lambda_00: the bases' arrival rates added up."""
    return math.fsum(base.arrival_rate for base in params.bases)


def depot_time(params: DepotMultiBaseSingleLRUMultiSRUInput) -> float:
    """T_00: transport from a base to the depot, then repair."""
    return params.transport_time_base_to_depot + params.mean_repair_time


def workshop_input(params: DepotMultiBaseSingleLRUMultiSRUInput) -> SingleBaseSingleLRUMultiSRUInput:
    """The depot's workshop as Model 4's input, for Steps 1 and 2: the LRU,
    named like the depot, with its price at the depot c_00 and T_00 as its
    repair time, the SRUs and the cost cap, under METRIC."""
    return SingleBaseSingleLRUMultiSRUInput(
        item_name=DEPOT,
        unit_cost=params.depot_unit_cost,
        mean_repair_time=depot_time(params),
        srus=params.srus,
        cost_cap=params.cost_cap,
        approximation="metric",
    )


def table_rows(params: DepotMultiBaseSingleLRUMultiSRUInput, *, raised_precision: bool = False) -> int:
    """The most rows `analytic_efficient_curve` can have, known without
    computing Step 3. It has at most one row per SRU solution and cost, and
    Step 3 gives each of Step 2's efficient solutions a curve of at most one
    row per base spare the rest of the cap pays for at the cheapest base.
    With Model 4's bound on Step 2's points (`workshop_input`) at most
    `STEP_2_ROWS_COMPUTED`, Step 2 is computed and its efficient solutions'
    curves counted; above it, every point of Step 2 is given a curve as
    long as the whole cap allows, which is far looser. Step 2 is computed
    at the precision the run uses: which of its points are efficient can
    differ within rounding. With one LRU price everywhere a cost is a total
    LRU stock, and Model 4's bound holds too. `ValueError` where Step 2 is
    computed and `check_computable` refuses."""
    step_2_rows = _workshop_table_rows(workshop_input(params))
    if step_2_rows > STEP_2_ROWS_COMPUTED:
        bound = step_2_rows * (_most_base_spares(params, params.cost_cap) + 1)
    else:
        step_2 = depot_solutions(params, raised_precision=raised_precision)
        efficient = step_2[step_2["efficient"]]
        bound = sum(
            _most_base_spares(params, params.cost_cap - _sru_cost(params, row) - params.depot_unit_cost * row[DEPOT_STOCK])
            + 1
            for _, row in efficient.iterrows()
        )
    if len({params.depot_unit_cost, *(base.unit_cost for base in params.bases)}) == 1:
        return min(step_2_rows, bound)
    return bound


def _most_base_spares(params: DepotMultiBaseSingleLRUMultiSRUInput, budget: float) -> int:
    return max(base_spares_within(params, budget).values())


# The work of one of Step 3's curves beyond its tables and its allocation, in
# the unit of Model 1's `work`
CURVE_WORK = 1000.0
# and of Step 2's depot table and curve for one SRU solution, beyond Model 4's
DEPOT_CURVE_WORK = 1500.0


def work(params: DepotMultiBaseSingleLRUMultiSRUInput, *, raised_precision: bool = False) -> float:
    """An estimate of the elementary steps `analytic_efficient_curve(params,
    raised_precision=raised_precision)` takes, known without running it:
    Model 4's `work` for Steps 1 and 2 on `workshop_input` and
    `DEPOT_CURVE_WORK` more for each of Step 1's solutions (Model 2's
    `allocation_steps` over the SRUs), then for each of Step 2's efficient
    solutions (`step_3_curves`) a table per base and
    Model 2's allocation over them, as long as the rest of the cap buys at
    the cheapest base, and each of those rows a point of the efficient
    curve."""
    curves, rows = step_3_curves(params, raised_precision=raised_precision)
    in_decimal = raised_precision_needed(params, raised_precision=raised_precision)
    bases = len(params.bases)
    row_work = DECIMAL_ROW_WORK if in_decimal else 1.0
    return finite_or_inf(
        _workshop_work(workshop_input(params), raised_precision=raised_precision)
        + (_sru_steps(params, in_decimal=in_decimal) + 1) * DEPOT_CURVE_WORK
        + curves * (CURVE_WORK + bases * TABLE_WORK)
        + rows * (bases * row_work + POINT_WORK)
        + allocation_work(rows, bases)
    )


def _saturated_stock(mean: float) -> float:
    # about where a Poisson pipeline's expected backorders fall below 1e-9
    return mean + 6.5 * math.sqrt(mean) + 5


def _expected_backorders(mean: float, stock: float) -> float:
    # a Poisson pipeline's, in its normal approximation
    if mean <= 0:
        return 0.0
    sigma = math.sqrt(mean)
    z = (stock - mean) / sigma
    density = math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    return sigma * (density - z * (1 - (1 + math.erf(z / math.sqrt(2))) / 2))


# how many SRU solutions step_3_curves looks at, evenly spread
_SAMPLES = 64


def _average_spare_cost(costs: list[float], means: list[float]) -> float:
    # weighted by pipeline mean plus one: the marginal allocation buys more of an item with more units in its pipeline
    weights = [mean + 1 for mean in means]
    return sum(cost * weight for cost, weight in zip(costs, weights, strict=True)) / sum(weights)


def _sru_levels(params: DepotMultiBaseSingleLRUMultiSRUInput) -> list[float]:
    return [as_work(level + 1) for level in max_sru_stock(workshop_input(params)).values()]


def _sru_steps(params: DepotMultiBaseSingleLRUMultiSRUInput, *, in_decimal: bool) -> float:
    srus = params.srus
    return allocation_steps(
        [sru.unit_cost for sru in srus],
        [sru.arrival_rate * sru.mean_repair_time for sru in srus],
        _sru_levels(params),
        params.cost_cap,
        in_decimal=in_decimal,
    )


def step_3_curves(params: DepotMultiBaseSingleLRUMultiSRUInput, *, raised_precision: bool = False) -> tuple[float, float]:
    """About how many efficient solutions Step 2 has, and how many rows
    their Step 3 curves have together, from the pipelines' means alone; a
    curve has a row per step of Model 2's allocation over the bases
    (`allocation_steps`) that the rest of the cap pays for. Until the
    depot's backorders vanish, Step 2's boundary has about a vertex per
    spare the cap buys at the SRUs' and the depot LRU's prices averaged
    with their pipeline means as weights, spread evenly in cost. Beyond, it
    is flat, and every point of Step 2 with enough depot stock for the
    depot's backorders to vanish lies on it. Step 1 is taken to take
    `allocation_steps` over the SRUs, its solutions' costs to grow evenly
    up to the SRUs' `saturation` and from there to the cap, and its k-th
    solution to leave the SRUs' pipelines, as one, the backorders of a
    pipeline of their means added up with k spares."""
    in_decimal = raised_precision_needed(params, raised_precision=raised_precision)
    cap, depot_cost = params.cost_cap, params.depot_unit_cost
    means = pipeline_means(params)
    base_costs = [base.unit_cost for base in params.bases]

    def curve_rows(budget: float, base_means: list[float]) -> float:
        levels = [max(budget, 0.0) / cost + 1 for cost in base_costs]
        return allocation_steps(base_costs, base_means, levels, max(budget, min(base_costs)), in_decimal=in_decimal)

    depot_mean = lru_arrival_rate(params) * depot_time(params)
    sru_costs = [sru.unit_cost for sru in params.srus]
    sru_means = [sru.arrival_rate * sru.mean_repair_time for sru in params.srus]
    saturated = depot_cost * _saturated_stock(depot_mean) + sum(
        cost * _saturated_stock(mean) for cost, mean in zip(sru_costs, sru_means, strict=True)
    )
    spent = min(cap, saturated)
    vertices = spent / _average_spare_cost([*sru_costs, depot_cost], [*sru_means, depot_mean]) + 1
    curves = vertices
    rows = vertices * curve_rows(cap - spent / 2, [means[base.base_name] for base in params.bases])
    steps = _sru_steps(params, in_decimal=in_decimal)
    saturated_steps, saturated_cost = saturation(sru_costs, sru_means, _sru_levels(params), in_decimal=in_decimal)
    middle, middle_cost = min(saturated_steps, steps), min(saturated_cost, cap)
    flat_means = [base.arrival_rate * params.transport_time_depot_to_base for base in params.bases]
    for first, last, cost_first, cost_last in ((0.0, middle, 0.0, middle_cost), (middle, steps, middle_cost, cap)):
        for i in range(_SAMPLES + 1):
            k = first + (last - first) * i / _SAMPLES
            sru_cost = cost_first + (cost_last - cost_first) * i / _SAMPLES
            mean = depot_mean + _expected_backorders(sum(sru_means), k)
            budget = cap - sru_cost - depot_cost * _saturated_stock(mean)
            points = max(budget / depot_cost + 1, 0.0)
            # the trapezoidal rule's weight
            weight = (last - first) / _SAMPLES / (2 if i in (0, _SAMPLES) else 1)
            curves += weight * points
            # the flat points' budgets fall evenly from `budget` to about 0
            rows += weight * points * curve_rows(budget / 2, flat_means)
    return curves, rows


def pipeline_means(params: DepotMultiBaseSingleLRUMultiSRUInput) -> dict[str, float]:
    """The largest mean of each pipeline the computation tabulates: the
    LRU's at the depot with no SRU stock (5.2), each SRU's (5.1), and each
    base's with no stock at the depot either (5.3). Each distribution's
    probability of zero is at least exp(-mean)."""
    lam_00 = lru_arrival_rate(params)
    srus = {sru.sru_name: sru.arrival_rate * sru.mean_repair_time for sru in params.srus}
    depot = lam_00 * depot_time(params) + math.fsum(srus.values())
    bases = {
        base.base_name: base.arrival_rate * (params.transport_time_depot_to_base + depot / lam_00)
        for base in params.bases
    }
    return {DEPOT: depot} | srus | bases


def check_computable(params: DepotMultiBaseSingleLRUMultiSRUInput) -> None:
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


def raised_precision_needed(params: DepotMultiBaseSingleLRUMultiSRUInput, *, raised_precision: bool = False) -> bool:
    """Whether the computation runs in `DECIMAL_DIGITS`-digit arithmetic."""
    return raised_precision or max(pipeline_means(params).values()) > RAISED_PRECISION_ABOVE


def precompute(
    raw: object, params: DepotMultiBaseSingleLRUMultiSRUInput, *, raised_precision: bool = False
) -> list[Check]:
    """How this input's table will be computed, as a record: the bases' and
    the SRUs' input paths, whether the SRUs' rates add up to the LRU's,
    the prices and the cost cap taken by default,
    the arithmetic and the pipeline distributions. `ValueError` if it
    cannot be computed at all (`check_computable`)."""
    check_computable(params)
    return [
        *_path_checks(raw, params),
        *_default_checks(raw, params),
        *_precision_checks(params, raised_precision=raised_precision),
        _approximation_check(),
    ]


def _path_checks(raw: object, params: DepotMultiBaseSingleLRUMultiSRUInput) -> list[Check]:
    lam_00 = lru_arrival_rate(params)
    checks = [check for base in getattr(raw, "bases", []) for check in base.path_checks()]
    checks += [check for sru in getattr(raw, "srus", []) for check in sru.path_checks(lam_00)]
    total = math.fsum(sru.arrival_rate for sru in params.srus)
    if abs(total - lam_00) > PATHS_AGREE_WITHIN * lam_00:
        checks.append(
            Check(
                "precompute",
                params.item_name,
                f"The SRUs' arrival rates add up to {total:g} per day, more than {PATHS_AGREE_WITHIN:.0%} away from "
                f"the bases' added up, {lam_00:g}; the model has every defect LRU with a defect in exactly one SRU.",
                "The bases' sum is used as the LRU's arrival rate at the workshop, and each SRU's own rate for its "
                "pipeline; check the bases' and the SRUs' rates or shares.",
                "warning",
            )
        )
    return checks


def _default_checks(raw: object, params: DepotMultiBaseSingleLRUMultiSRUInput) -> list[Check]:
    items = getattr(raw, "items", None)
    if not items:
        return []
    unit_cost = items[0].unit_cost
    checks = []
    if raw.depot_unit_cost is None:
        checks.append(
            Check("precompute", DEPOT, "No depot_unit_cost was given.", f"The item's unit_cost, {unit_cost:,.15g}, is used.", "info")
        )
    checks += [
        Check(
            "precompute",
            base.base_name,
            "No unit_cost was given for this base.",
            f"The item's unit_cost, {unit_cost:,.15g}, is used.",
            "info",
        )
        for base in raw.bases
        if base.unit_cost is None
    ]
    if raw.cost_cap is None:
        checks.append(
            Check(
                "precompute",
                "all",
                "No cost_cap was given.",
                f"cost_cap is {params.cost_cap:,.15g}: Model 1's default horizon of spare LRUs for the whole fleet's "
                "pipeline with no stock anywhere, each at the dearest price of a spare LRU.",
                "info",
            )
        )
    return checks


def _precision_checks(params: DepotMultiBaseSingleLRUMultiSRUInput, *, raised_precision: bool) -> list[Check]:
    means = pipeline_means(params)
    sru_names = {sru.sru_name for sru in params.srus}
    in_decimal = (
        f"The SRUs', the depot's and the bases' recursions and the running totals of expected backorders are "
        f"computed in {DECIMAL_DIGITS}-digit decimal arithmetic, and the results rounded to doubles."
    )

    def without(name: str) -> str:
        if name == DEPOT:
            return " with no SRU stock"
        return "" if name in sru_names else " with no stock at the depot or of any SRU"

    checks = [
        Check(
            "precompute",
            name,
            f"The mean number of units in its pipeline{without(name)} is {mean:g}, above "
            f"{RAISED_PRECISION_ABOVE:g}. The recursion starts from exp(-{mean:g}) or a larger value: double "
            "precision cannot represent that beyond about 708, and below that its rounding residue grows with "
            "the mean.",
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


def _approximation_check() -> Check:
    return Check(
        "precompute",
        "all",
        "The approximation is metric, the only one the source gives for this model.",
        "The number of LRUs in repair at the depot and every base's pipeline are taken as Poisson (METRIC).",
        "info",
    )


def postcheck(
    params: DepotMultiBaseSingleLRUMultiSRUInput, table: pd.DataFrame, *, raised_precision: bool = False
) -> list[Check]:
    """What the computed table shows that its reader has to know: values
    below zero, expected backorders that go up with the base stock on one
    of Step 3's curves (one SRU solution and depot stock) or, with one LRU
    price everywhere, with the total LRU stock on one SRU solution's curve,
    and the rows where a pipeline was taken as empty, with what would
    remove them."""
    findings = out_of_range(
        table,
        {
            "expected_backorders": (0.0, None),
            "depot_expected_backorders": (0.0, None),
            "sru_expected_backorders": (0.0, None),
        },
    )
    base_stock = table[[f"stock_level_{base.base_name}" for base in params.bases]].sum(axis=1)
    by_curve = table.assign(base_stock=base_stock).sort_values(["sru_step", DEPOT_STOCK, "base_stock"], kind="stable")
    rises = by_curve.groupby(["sru_step", DEPOT_STOCK])["expected_backorders"].diff() > 0
    if rises.any():
        first = by_curve.loc[rises[rises].index[0]]
        findings.append(
            f"expected_backorders goes up with the base stock on one of Step 3's curves in {int(rises.sum())} of "
            f"{len(table)} rows, the first at SRU solution {int(first['sru_step'])}, depot stock "
            f"{int(first[DEPOT_STOCK])} and base stock {int(first['base_stock'])}."
        )
    if len({params.depot_unit_cost, *(base.unit_cost for base in params.bases)}) == 1:
        # with one price, each row is the least backorders at its SRU solution and total LRU stock
        lru_stock = base_stock + table[DEPOT_STOCK]
        by_stock = table.assign(lru_stock=lru_stock).sort_values(["sru_step", "lru_stock"], kind="stable")
        rises = by_stock.groupby("sru_step")["expected_backorders"].diff() > 0
        if rises.any():
            first = by_stock.loc[rises[rises].index[0]]
            findings.append(
                f"expected_backorders goes up with the LRU stock in {int(rises.sum())} of {len(table)} rows, the "
                f"first at SRU solution {int(first['sru_step'])} and LRU stock {int(first['lru_stock'])}."
            )
    empty = table["depot_distribution"] == "empty"
    if empty.any():
        findings.append(
            f"The LRU's pipeline at the depot has no positive mean in {int(empty.sum())} of {len(table)} rows, the "
            f"first at solution {empty.idxmax()}; with no transport time to the depot and no repair time it was "
            "taken as empty there, although it holds a small positive number of units."
        )
    empty = table["base_distribution"] == "empty"
    if empty.any():
        findings.append(
            f"The bases' pipelines have no positive mean in {int(empty.sum())} of {len(table)} rows, the first at "
            f"solution {empty.idxmax()}; with no transport time from the depot they were taken as empty there, "
            "although they hold a small positive number of units."
        )
    if not findings:
        return [Check("postcheck", "all", "Every value is within its valid range.", "", "info")]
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


def _sru_stock(params: DepotMultiBaseSingleLRUMultiSRUInput, row: pd.Series) -> dict[str, int]:
    return {f"stock_level_{sru.sru_name}": int(row[f"stock_level_{sru.sru_name}"]) for sru in params.srus}


def _sru_cost(params: DepotMultiBaseSingleLRUMultiSRUInput, row: pd.Series) -> float:
    # as Model 4's sru_steps adds it up, so that the LRU spares left over are the same
    return math.fsum(sru.unit_cost * int(row[f"stock_level_{sru.sru_name}"]) for sru in params.srus)


def sru_solutions(params: DepotMultiBaseSingleLRUMultiSRUInput, *, raised_precision: bool = False) -> pd.DataFrame:
    """Step 1: Model 4's efficient SRU solutions for the depot's workshop
    (`workshop_input`), every step whose SRU cost is within `cost_cap`. One
    row per step (index `sru_step`), Model 4's `sru_solutions` columns."""
    check_computable(params)
    workshop = workshop_input(params)
    raised = raised_precision_needed(params, raised_precision=raised_precision)
    steps = sru_steps(workshop, sru_tables(workshop, raised_precision=raised))
    return steps.astype({"expected_backorders": float, "backorder_variance": float})


def depot_lru_table(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    sru_ebo: float,
    max_stock_level: int,
    *,
    raised_precision: bool = False,
) -> tuple[pd.DataFrame, str]:
    """The LRU's backorder table at the depot for its stock
    0..max_stock_level, given the SRUs' summed EBO_i0, and which
    distribution it was computed from. The number of LRUs in repair is
    Poisson with mean (5.2): Model 1's `backorder_table` with lambda_00 and
    that mean divided by it as the time. Empty (`empty_pipeline_table`)
    where that time is not positive as a double, which only happens with
    no transport time to the depot and no repair time."""
    lam_00 = lru_arrival_rate(params)
    pipeline_time = depot_time(params) + sru_ebo / lam_00
    if pipeline_time <= 0:
        return empty_pipeline_table(DEPOT, 0.0, params.depot_unit_cost, max_stock_level), "empty"
    poisson = SingleBaseSingleLRUInput(
        arrival_rate=lam_00,
        mean_repair_time=pipeline_time,
        unit_cost=params.depot_unit_cost,
        max_stock_level=max_stock_level,
        item_name=DEPOT,
    )
    raised = raised_precision_needed(params, raised_precision=raised_precision)
    return backorder_table(poisson, raised_precision=raised), "poisson"


def _depot_curve(
    params: DepotMultiBaseSingleLRUMultiSRUInput, step: int, solution: pd.Series, *, raised_precision: bool
) -> pd.DataFrame:
    sru_cost = _sru_cost(params, solution)
    sru_ebo = float(solution["expected_backorders"])
    depot, distribution = depot_lru_table(
        params, sru_ebo, lru_spares_within(workshop_input(params), sru_cost), raised_precision=raised_precision
    )
    depot_stock = depot.index.to_numpy()
    depot_ebo = depot["expected_backorders"].to_numpy()
    return pd.DataFrame(
        {
            DEPOT_STOCK: depot_stock,
            **_sru_stock(params, solution),
            "sru_step": step,
            "cumulative_cost": params.depot_unit_cost * depot_stock + sru_cost,
            "expected_backorders": lru_arrival_rate(params) * params.transport_time_depot_to_base + depot_ebo,
            "depot_expected_backorders": depot_ebo,
            "sru_expected_backorders": sru_ebo,
            "depot_distribution": distribution,
        }
    )


def depot_curves(params: DepotMultiBaseSingleLRUMultiSRUInput, *, raised_precision: bool = False) -> Iterator[pd.DataFrame]:
    """Step 2's curves: for each SRU solution of Step 1 in turn, one row per
    depot LRU stock s_00 = 0, 1, ... while the total cost is within
    `cost_cap`, with no stock at the bases: the depot's and every SRU's
    stock, `sru_step`, `cumulative_cost`, `expected_backorders` (5.5),
    `depot_expected_backorders` (EBO_00), `sru_expected_backorders` (the
    SRUs' summed EBO_i0) and `depot_distribution` (`depot_lru_table`'s)."""
    check_computable(params)
    raised = raised_precision_needed(params, raised_precision=raised_precision)
    workshop = workshop_input(params)
    for step, solution in sru_steps(workshop, sru_tables(workshop, raised_precision=raised)).iterrows():
        yield _depot_curve(params, int(step), solution, raised_precision=raised)


def depot_solutions(params: DepotMultiBaseSingleLRUMultiSRUInput, *, raised_precision: bool = False) -> pd.DataFrame:
    """Step 2's convex hull: Model 4's `efficient_curve` over `depot_curves`,
    every point with `efficient`, whether it is one of Step 2's efficient
    solutions."""
    return efficient_curve(depot_curves(params, raised_precision=raised_precision))


def cost_cap_allowance(params: DepotMultiBaseSingleLRUMultiSRUInput) -> float:
    """How far over `cost_cap` a solution may cost and still be within it:
    `COST_CAP_TOLERANCE` spares of the cheapest kind at the depot, as Model
    4 allows on `workshop_input`."""
    return COST_CAP_TOLERANCE * min(params.depot_unit_cost, *(sru.unit_cost for sru in params.srus))


def base_spares_within(params: DepotMultiBaseSingleLRUMultiSRUInput, budget: float) -> dict[str, int]:
    """For each base, the most spare LRUs there alone that `budget` pays
    for, with `cost_cap_allowance`; none when it pays for none."""
    allowance = cost_cap_allowance(params)
    return {base.base_name: max(math.floor((budget + allowance) / base.unit_cost), 0) for base in params.bases}


def lru_cost(params: DepotMultiBaseSingleLRUMultiSRUInput, depot_stock: int, base_stock: pd.DataFrame) -> np.ndarray:
    """c_00 s_00 + sum_j c_0j s_0j for each row of `base_stock` (one
    `stock_level_<base_name>` column per base), the spares at each price
    counted first, so that two stocks with as many spares at every price
    cost exactly the same."""
    counts: dict[float, np.ndarray] = {params.depot_unit_cost: np.full(len(base_stock), depot_stock)}
    for base in params.bases:
        counts[base.unit_cost] = counts.get(base.unit_cost, 0) + base_stock[f"stock_level_{base.base_name}"].to_numpy()
    return sum(price * count for price, count in sorted(counts.items()))


def base_tables(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    depot_ebo: float,
    max_stock_levels: dict[str, int],
    *,
    raised_precision: bool = False,
) -> dict[str, pd.DataFrame]:
    """Each base's backorder table for its stock 0..max_stock_levels[name],
    with its price c_0j, given the depot's EBO_00: its pipeline is Poisson
    with mean (5.3), Model 1's `backorder_table` with lambda_0j and T_db +
    EBO_00 / lambda_00 as the time. Empty (`empty_pipeline_table`) where
    that time is not positive as a double, which only happens with no
    transport time from the depot. At raised precision the tables hold
    `Decimal` values."""
    raised = raised_precision_needed(params, raised_precision=raised_precision)
    pipeline_time = params.transport_time_depot_to_base + depot_ebo / lru_arrival_rate(params)
    tables = {}
    for base in params.bases:
        levels = max_stock_levels[base.base_name]
        if pipeline_time <= 0:
            zero = Decimal(0) if raised else 0.0
            tables[base.base_name] = empty_pipeline_table(base.base_name, zero, base.unit_cost, levels)
            continue
        poisson = SingleBaseSingleLRUInput(
            arrival_rate=base.arrival_rate,
            mean_repair_time=pipeline_time,
            unit_cost=base.unit_cost,
            max_stock_level=levels,
            item_name=base.base_name,
        )
        tables[base.base_name] = backorder_table(poisson, raised_precision=raised, decimal_values=raised)
    return tables


def base_curve(
    params: DepotMultiBaseSingleLRUMultiSRUInput, depot_solution: pd.Series, *, raised_precision: bool = False
) -> pd.DataFrame:
    """Step 3 for one of Step 2's solutions (a row of `depot_solutions`):
    Model 2's `efficient_solutions` over `base_tables`, each base at its own
    price, for k = 0, 1, ... base spares while the total cost is within
    `cost_cap`; the step that crosses it ends the source's sequence and is
    dropped, as in Step 1. One row per k: the depot's, every base's and
    every SRU's stock, `sru_step`, `cumulative_cost` (`lru_cost` and the
    SRUs'), `expected_backorders` (5.6), the solution's
    `depot_expected_backorders`, `sru_expected_backorders` and
    `depot_distribution`, and `base_distribution` (`poisson` or `empty`)."""
    depot_stock = int(depot_solution[DEPOT_STOCK])
    sru_cost = _sru_cost(params, depot_solution)
    budget = params.cost_cap - sru_cost - params.depot_unit_cost * depot_stock
    # one row past what the budget pays for at each base, so that the step crossing it can be taken
    levels = {name: level + 1 for name, level in base_spares_within(params, budget).items()}
    depot_ebo = float(depot_solution["depot_expected_backorders"])
    tables = base_tables(params, depot_ebo, levels, raised_precision=raised_precision)
    cheapest = min(base.unit_cost for base in params.bases)
    allocation = efficient_solutions(tables, max(budget, cheapest))
    cost = lru_cost(params, depot_stock, allocation) + sru_cost
    within = cost <= params.cost_cap + cost_cap_allowance(params)
    allocation, cost = allocation[within], cost[within]
    empty = params.transport_time_depot_to_base + depot_ebo / lru_arrival_rate(params) <= 0
    return pd.DataFrame(
        {
            DEPOT_STOCK: depot_stock,
            **{column: allocation[column].to_numpy() for column in allocation.filter(like="stock_level_")},
            **_sru_stock(params, depot_solution),
            "sru_step": int(depot_solution["sru_step"]),
            "cumulative_cost": cost,
            "expected_backorders": allocation["expected_backorders"].to_numpy(),
            "depot_expected_backorders": depot_ebo,
            "sru_expected_backorders": float(depot_solution["sru_expected_backorders"]),
            "depot_distribution": depot_solution["depot_distribution"],
            "base_distribution": "empty" if empty else "poisson",
        }
    )


def _least_at_each_cost(curves: list[pd.DataFrame]) -> pd.DataFrame:
    """At each cost, the row with the least expected backorders; of equal
    ones, the one given first."""
    rows = pd.concat(curves, ignore_index=True)
    order = rows.sort_values(["cumulative_cost", "expected_backorders"], kind="stable")
    return order.drop_duplicates("cumulative_cost").reset_index(drop=True)


def restricted_curves(
    params: DepotMultiBaseSingleLRUMultiSRUInput, *, raised_precision: bool = False
) -> Iterator[pd.DataFrame]:
    """Step 3's curves, gathered by SRU solution: for each SRU solution that
    one of Step 2's efficient solutions has, in turn, the `base_curve`s of
    those solutions, keeping at each cost the row with the least expected
    backorders (of equal ones, the one with the least depot stock). A point
    left out has the same cost as one kept and no fewer expected
    backorders, so the convex hull of all of Step 3's points is that of
    these. With one LRU price everywhere, a cost is a total LRU stock."""
    check_computable(params)
    raised = raised_precision_needed(params, raised_precision=raised_precision)
    step_2 = depot_solutions(params, raised_precision=raised)
    efficient = step_2[step_2["efficient"]].sort_values(["sru_step", DEPOT_STOCK])
    for _, solutions in efficient.groupby("sru_step", sort=True):
        yield _least_at_each_cost([base_curve(params, row, raised_precision=raised) for _, row in solutions.iterrows()])


def analytic_efficient_curve(
    params: DepotMultiBaseSingleLRUMultiSRUInput, *, raised_precision: bool = False
) -> pd.DataFrame:
    """Step 3's convex hull: Model 4's `efficient_curve(restricted_curves(params))`,
    at raised precision if asked; `ValueError` before anything is computed
    if the input cannot be (`check_computable`)."""
    check_computable(params)
    return efficient_curve(restricted_curves(params, raised_precision=raised_precision))
