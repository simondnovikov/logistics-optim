"""Model 5: the source's three steps for the efficient curve of a depot
holding the workshop, spare LRUs and spare SRUs, and several bases holding
spare LRUs.

Reference: Svanberg, Section 5, equations (5.1)-(5.6) and Steps 1-3.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from decimal import Decimal

import pandas as pd

from ...checks import Check, out_of_range
from ..depot_multi_base_single_lru.compute import empty_pipeline_table
from ..depot_multi_base_single_lru.schema import DEPOT
from ..single_base_multi_lru.compute import efficient_solutions
from ..single_base_single_lru.compute import (
    DECIMAL_DIGITS,
    RAISED_PRECISION_ABOVE,
    backorder_table,
    basket_for_target,  # noqa: F401 - re-exported, generic over table shape
    decimal_context,
)
from ..single_base_single_lru.raw_schema import PATHS_AGREE_WITHIN
from ..single_base_single_lru.schema import SingleBaseSingleLRUInput
from ..single_base_single_lru_multi_sru.compute import (
    basket_for_availability_targets,  # noqa: F401 - re-exported, the same table shape
    efficient_curve,
    lru_spares_within,
    sru_steps,
    sru_tables,
)
from ..single_base_single_lru_multi_sru.compute import (
    table_rows as _workshop_table_rows,
)
from ..single_base_single_lru_multi_sru.schema import SingleBaseSingleLRUMultiSRUInput
from .schema import DepotMultiBaseSingleLRUMultiSRUInput

DEPOT_STOCK = f"stock_level_{DEPOT}"


def lru_arrival_rate(params: DepotMultiBaseSingleLRUMultiSRUInput) -> float:
    """lambda_00: the bases' arrival rates added up."""
    return math.fsum(base.arrival_rate for base in params.bases)


def depot_time(params: DepotMultiBaseSingleLRUMultiSRUInput) -> float:
    """T_00: transport from a base to the depot, then repair."""
    return params.transport_time_base_to_depot + params.mean_repair_time


def workshop_input(params: DepotMultiBaseSingleLRUMultiSRUInput) -> SingleBaseSingleLRUMultiSRUInput:
    """The depot's workshop as Model 4's input, for Steps 1 and 2: the LRU,
    named like the depot, with T_00 as its repair time, the SRUs and the
    cost cap, under METRIC."""
    return SingleBaseSingleLRUMultiSRUInput(
        item_name=DEPOT,
        unit_cost=params.unit_cost,
        mean_repair_time=depot_time(params),
        srus=params.srus,
        cost_cap=params.cost_cap,
        approximation="metric",
    )


def table_rows(params: DepotMultiBaseSingleLRUMultiSRUInput) -> int:
    """The most rows `analytic_efficient_curve` can have, known without
    computing it: it has at most one row per SRU solution and total LRU
    stock, as Model 4's table has exactly, so Model 4's bound."""
    return _workshop_table_rows(workshop_input(params))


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
    the arithmetic and the pipeline distributions. `ValueError` if it
    cannot be computed at all (`check_computable`)."""
    check_computable(params)
    return [
        *_path_checks(raw, params),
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
    below zero, expected backorders that go up with the LRU stock on one
    SRU solution's curve, and the rows where a pipeline was taken as empty,
    with what would remove them."""
    findings = out_of_range(
        table,
        {
            "expected_backorders": (0.0, None),
            "depot_expected_backorders": (0.0, None),
            "sru_expected_backorders": (0.0, None),
        },
    )
    lru_stock = table[[DEPOT_STOCK, *(f"stock_level_{base.base_name}" for base in params.bases)]].sum(axis=1)
    by_curve = table.assign(lru_stock=lru_stock).sort_values(["sru_step", "lru_stock"], kind="stable")
    rises = by_curve.groupby("sru_step")["expected_backorders"].diff() > 0
    if rises.any():
        first = by_curve.loc[rises[rises].index[0]]
        findings.append(
            f"expected_backorders goes up with the LRU stock in {int(rises.sum())} of {len(table)} rows, the first "
            f"at SRU solution {int(first['sru_step'])} and LRU stock {int(first['lru_stock'])}."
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
        return empty_pipeline_table(DEPOT, 0.0, params.unit_cost, max_stock_level), "empty"
    poisson = SingleBaseSingleLRUInput(
        arrival_rate=lam_00,
        mean_repair_time=pipeline_time,
        unit_cost=params.unit_cost,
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
            "cumulative_cost": params.unit_cost * depot_stock + sru_cost,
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


def base_tables(
    params: DepotMultiBaseSingleLRUMultiSRUInput,
    depot_ebo: float,
    max_stock_level: int,
    *,
    raised_precision: bool = False,
) -> dict[str, pd.DataFrame]:
    """Each base's backorder table for base stock 0..max_stock_level, given
    the depot's EBO_00: its pipeline is Poisson with mean (5.3), Model 1's
    `backorder_table` with lambda_0j and T_db + EBO_00 / lambda_00 as the
    time. Empty (`empty_pipeline_table`) where that time is not positive
    as a double, which only happens with no transport time from the depot.
    At raised precision the tables hold `Decimal` values."""
    raised = raised_precision_needed(params, raised_precision=raised_precision)
    pipeline_time = params.transport_time_depot_to_base + depot_ebo / lru_arrival_rate(params)
    tables = {}
    for base in params.bases:
        if pipeline_time <= 0:
            zero = Decimal(0) if raised else 0.0
            tables[base.base_name] = empty_pipeline_table(base.base_name, zero, params.unit_cost, max_stock_level)
            continue
        poisson = SingleBaseSingleLRUInput(
            arrival_rate=base.arrival_rate,
            mean_repair_time=pipeline_time,
            unit_cost=params.unit_cost,
            max_stock_level=max_stock_level,
            item_name=base.base_name,
        )
        tables[base.base_name] = backorder_table(poisson, raised_precision=raised, decimal_values=raised)
    return tables


def base_curve(
    params: DepotMultiBaseSingleLRUMultiSRUInput, depot_solution: pd.Series, *, raised_precision: bool = False
) -> pd.DataFrame:
    """Step 3 for one of Step 2's solutions (a row of `depot_solutions`):
    Model 2's `efficient_solutions` over `base_tables`, for k = 0, 1, ...
    base spares while the total cost is within `cost_cap`. One row per k:
    the depot's, every base's and every SRU's stock, `sru_step`,
    `cumulative_cost`, `expected_backorders` (5.6), the solution's
    `depot_expected_backorders`, `sru_expected_backorders` and
    `depot_distribution`, and `base_distribution` (`poisson` or `empty`)."""
    depot_stock = int(depot_solution[DEPOT_STOCK])
    sru_cost = _sru_cost(params, depot_solution)
    levels = lru_spares_within(workshop_input(params), sru_cost) - depot_stock
    depot_ebo = float(depot_solution["depot_expected_backorders"])
    tables = base_tables(params, depot_ebo, levels, raised_precision=raised_precision)
    allocation = efficient_solutions(tables, params.unit_cost * max(levels, 1)).loc[:levels]
    lru_stock = depot_stock + allocation.index.to_numpy()
    empty = params.transport_time_depot_to_base + depot_ebo / lru_arrival_rate(params) <= 0
    return pd.DataFrame(
        {
            DEPOT_STOCK: depot_stock,
            **{column: allocation[column].to_numpy() for column in allocation.filter(like="stock_level_")},
            **_sru_stock(params, depot_solution),
            "sru_step": int(depot_solution["sru_step"]),
            "cumulative_cost": params.unit_cost * lru_stock + sru_cost,
            "expected_backorders": allocation["expected_backorders"].to_numpy(),
            "depot_expected_backorders": depot_ebo,
            "sru_expected_backorders": float(depot_solution["sru_expected_backorders"]),
            "depot_distribution": depot_solution["depot_distribution"],
            "base_distribution": "empty" if empty else "poisson",
        }
    )


def _best_split(params: DepotMultiBaseSingleLRUMultiSRUInput, curves: list[pd.DataFrame]) -> pd.DataFrame:
    """At each total LRU stock, the row with the least expected backorders;
    of equal ones, the one given first."""
    rows = pd.concat(curves, ignore_index=True)
    lru_stock = rows[[DEPOT_STOCK, *(f"stock_level_{base.base_name}" for base in params.bases)]].sum(axis=1)
    order = rows.assign(lru_stock=lru_stock).sort_values(["lru_stock", "expected_backorders"], kind="stable")
    return order.drop_duplicates("lru_stock").drop(columns="lru_stock").reset_index(drop=True)


def restricted_curves(
    params: DepotMultiBaseSingleLRUMultiSRUInput, *, raised_precision: bool = False
) -> Iterator[pd.DataFrame]:
    """Step 3's curves, gathered by SRU solution: for each SRU solution that
    one of Step 2's efficient solutions has, in turn, the `base_curve`s of
    those solutions, keeping at each total LRU stock (depot and bases) the
    row with the least expected backorders (of equal ones, the one with
    the least depot stock). A point left out has the same cost as one kept
    and no fewer expected backorders, so the convex hull of all of Step 3's
    points is that of these."""
    check_computable(params)
    raised = raised_precision_needed(params, raised_precision=raised_precision)
    step_2 = depot_solutions(params, raised_precision=raised)
    efficient = step_2[step_2["efficient"]].sort_values(["sru_step", DEPOT_STOCK])
    for _, solutions in efficient.groupby("sru_step", sort=True):
        yield _best_split(params, [base_curve(params, row, raised_precision=raised) for _, row in solutions.iterrows()])


def analytic_efficient_curve(
    params: DepotMultiBaseSingleLRUMultiSRUInput, *, raised_precision: bool = False
) -> pd.DataFrame:
    """Step 3's convex hull: Model 4's `efficient_curve(restricted_curves(params))`,
    at raised precision if asked; `ValueError` before anything is computed
    if the input cannot be (`check_computable`)."""
    check_computable(params)
    return efficient_curve(restricted_curves(params, raised_precision=raised_precision))
