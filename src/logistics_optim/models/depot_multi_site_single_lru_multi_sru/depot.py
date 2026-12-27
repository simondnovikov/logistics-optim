"""Model 5: the source's Steps 1 and 2, the stocks of spare SRUs and spare LRUs at the depot.

Reference: Svanberg, Section 5.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping

import numpy as np
import pandas as pd

from ...tails import grouped_backorders
from ..depot_multi_site_single_lru.compute import empty_pipeline_columns
from ..depot_multi_site_single_lru.schema import DEPOT
from ..single_site_single_lru.compute import (
    Columns,
    backorder_columns,
    check_finite_product,
    columns_table,
)
from ..single_site_single_lru.schema import SingleSiteSingleLRUInput
from ..single_site_single_lru_multi_sru.compute import (
    efficient_points,
    lru_spares_within,
    sru_steps,
    sru_tables,
)
from .pipelines import (
    DEPOT_STOCK,
    _least_stocks,
    _of_srus,
    _sru_cost,
    check_computable,
    depot_time,
    lru_demand_rate,
    workshop_input,
)
from .schema import DepotMultiSiteSingleLRUMultiSRUInput

# a curve before it is a table: its columns by name, some of them one value for every row
Curve = dict[str, object]


def _columns(curve: Curve) -> Columns:
    """`curve` with every column as long as `cumulative_cost`."""
    rows = len(curve["cumulative_cost"])
    return {
        name: column if isinstance(column, np.ndarray) else np.full(rows, column, dtype=object if isinstance(column, str) else None)
        for name, column in curve.items()
    }


def _stacked(curves: Iterable[Curve]) -> pd.DataFrame:
    """The curves' rows one after another, as one table."""
    return pd.DataFrame(_concatenated(curves))


def _concatenated(curves: Iterable[Curve]) -> Columns:
    columns = [_columns(curve) for curve in curves]
    # each column let go once it is copied, so that the rows are not held twice
    return {name: np.concatenate([own.pop(name) for own in columns]) for name in list(columns[0])}


def _sru_stock(params: DepotMultiSiteSingleLRUMultiSRUInput, row: Mapping) -> dict[str, int]:
    return {f"stock_level_{sru.sru_name}": int(row[f"stock_level_{sru.sru_name}"]) for sru in params.srus}


def sru_solutions(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Step 1: Model 4's efficient SRU solutions for the depot's workshop
    (`workshop_input`), every step whose SRU cost is within `cost_cap`. One
    row per step (index `sru_step`), Model 4's `sru_solutions` columns. From
    the SRUs' `least_stocks` (`analytic_efficient_curve`), as there."""
    check_computable(params, raised_precision=raised_precision)
    steps = _sru_steps(params, _least_stocks(params, least_stocks), raised_precision=raised_precision)
    return steps.astype({"expected_backorders": float, "backorder_variance": float})


def _sru_steps(
    params: DepotMultiSiteSingleLRUMultiSRUInput, least: Mapping[str, int], *, raised_precision: bool
) -> pd.DataFrame:
    workshop, held = workshop_input(params), _of_srus(params, least)
    tables = sru_tables(workshop, raised_precision=raised_precision, least_stocks=held)
    return sru_steps(workshop, tables, least_stocks=held)


def depot_lru_table(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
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
    no transit time to the depot and no repair time."""
    columns, distribution = _depot_lru_columns(params, sru_ebo, max_stock_level, raised_precision=raised_precision)
    return columns_table(columns, DEPOT, params.depot_unit_price), distribution


def _depot_pipeline_time(params: DepotMultiSiteSingleLRUMultiSRUInput, sru_ebo: float) -> float:
    return depot_time(params) + sru_ebo / lru_demand_rate(params)


def _depot_lru_columns(
    params: DepotMultiSiteSingleLRUMultiSRUInput, sru_ebo: float, max_stock_level: int, *, raised_precision: bool
) -> tuple[Columns, str]:
    """`depot_lru_table`'s computation, on arrays."""
    pipeline_time = _depot_pipeline_time(params, sru_ebo)
    if pipeline_time <= 0:
        return empty_pipeline_columns(0.0, max_stock_level), "empty"
    poisson = SingleSiteSingleLRUInput(
        demand_rate=lru_demand_rate(params),
        repair_turnaround_time=pipeline_time,
        unit_price=params.depot_unit_price,
        max_stock_level=max_stock_level,
        item_name=DEPOT,
    )
    return backorder_columns(poisson, raised_precision=raised_precision), "poisson"


def _poisson_pipeline(name: str, demand_rate: float, pipeline_time: float, stop: int) -> tuple[float, float, int]:
    """A Poisson pipeline, or an empty one where its time is not positive,
    with a table of `stop` rows, as `logistics_optim.tails` takes it."""
    mean = demand_rate * pipeline_time if pipeline_time > 0 else 0.0
    check_finite_product(name, mean)
    return mean, 0.0, stop


def _depot_backorders(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
    solutions: Iterable[Mapping],
    least: Mapping[str, int],
    *,
    raised_precision: bool,
) -> Iterator[np.ndarray]:
    """EBO_00 by depot stock for each of Step 1's solutions in turn
    (`depot_lru_table`), from the depot's `least` stock on, as many more as
    the rest of the cap pays for; in doubles many solutions' together
    (`logistics_optim.tails.grouped_backorders`)."""
    workshop, lowest = workshop_input(params), least[DEPOT]
    arguments = (
        (
            float(solution["expected_backorders"]),
            lowest + lru_spares_within(workshop, _sru_cost(params, solution, least)),
        )
        for solution in solutions
    )
    if raised_precision:
        for sru_ebo, top in arguments:
            columns, _ = _depot_lru_columns(params, sru_ebo, top, raised_precision=True)
            yield columns["expected_backorders"][lowest:]
        return
    lam_00 = lru_demand_rate(params)
    pipelines = (
        [_poisson_pipeline(DEPOT, lam_00, _depot_pipeline_time(params, sru_ebo), top + 1)] for sru_ebo, top in arguments
    )
    for (table,) in grouped_backorders(pipelines):
        yield table.ebo[lowest:]


def _depot_curve(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
    step: int,
    solution: Mapping,
    depot_ebo: np.ndarray,
    least: Mapping[str, int],
) -> Curve:
    sru_cost = _sru_cost(params, solution, least)
    sru_ebo = float(solution["expected_backorders"])
    bought = np.arange(len(depot_ebo))
    return {
        DEPOT_STOCK: least[DEPOT] + bought,
        **_sru_stock(params, solution),
        "sru_step": step,
        "cumulative_cost": params.depot_unit_price * bought + sru_cost,
        "expected_backorders": lru_demand_rate(params) * params.transit_time_depot_to_site + depot_ebo,
        "depot_expected_backorders": depot_ebo,
        "sru_expected_backorders": sru_ebo,
        "depot_distribution": "poisson" if _depot_pipeline_time(params, sru_ebo) > 0 else "empty",
    }


def depot_curves(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> Iterator[pd.DataFrame]:
    """Step 2's curves: for each SRU solution of Step 1 in turn, one row per
    depot LRU stock s_00 = 0, 1, ... while the total cost is within
    `cost_cap`, with no stock at the sites: the depot's and every SRU's
    stock, `sru_step`, `cumulative_cost`, `expected_backorders` (5.5),
    `depot_expected_backorders` (EBO_00), `sru_expected_backorders` (the
    SRUs' summed EBO_i0) and `depot_distribution` (`depot_lru_table`'s).
    From `least_stocks` (`analytic_efficient_curve`) the depot's stock
    starts at its own; (5.5) stays that of no stock at the sites, whatever
    they hold."""
    least = _least_stocks(params, least_stocks)
    for curve in _depot_curves(params, least, raised_precision=raised_precision):
        yield pd.DataFrame(_columns(curve))


def _depot_curves(
    params: DepotMultiSiteSingleLRUMultiSRUInput, least: Mapping[str, int], *, raised_precision: bool
) -> Iterator[Curve]:
    check_computable(params, raised_precision=raised_precision)
    steps = _sru_steps(params, least, raised_precision=raised_precision)
    solutions = steps.to_dict("records")
    backorders = _depot_backorders(params, solutions, least, raised_precision=raised_precision)
    for step, solution, depot_ebo in zip(steps.index.tolist(), solutions, backorders, strict=True):
        yield _depot_curve(params, step, solution, depot_ebo, least)


def depot_solutions(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Step 2's convex hull: Model 4's `efficient_curve` over `depot_curves`,
    every point with `efficient`, whether it is one of Step 2's efficient
    solutions."""
    least = _least_stocks(params, least_stocks)
    return efficient_points(_stacked(_depot_curves(params, least, raised_precision=raised_precision)))
