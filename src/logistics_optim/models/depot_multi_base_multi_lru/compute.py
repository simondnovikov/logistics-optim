"""Model 10: Model 3's efficient curve for each LRU, and the total efficient
curve made from their segments, the steepest first.

Reference: Svanberg, Section 3.6, over Section 3's equations (3.1)-(3.28).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import replace

import numpy as np
import pandas as pd

from ...availability import (
    aircraft_availability,
    insert_availability,
    pooled_units_checks,
)
from ...checks import Check
from ...pipeline_start import (
    ItemStart,
    PipelineStart,
    no_start,
    pay_for_start,
    start_checks,
    starting_stocks,
)
from ...precision import (
    check_pipelines_computable,
    pipeline_precision_checks,
    rounded_sum,
    rounding_checks,
)
from ..depot_multi_base_single_lru import compute as model_3
from ..depot_multi_base_single_lru.compute import COST_CAP_TOLERANCE
from ..depot_multi_base_single_lru.schema import DEPOT, DepotMultiBaseSingleLRUInput
from ..single_base_multi_lru.compute import (
    allocation_range_checks,
    allocation_steps,
    allocation_work,
    basket_for_availability_targets,  # noqa: F401 - re-exported, its rows are steps too
    existing_quantity_checks,
    undefined_availability_checks,
)
from ..single_base_single_lru.compute import (
    as_work,
    basket_for_target,  # noqa: F401 - re-exported, generic over table shape
    finite_or_inf,
)
from .schema import BaseStock, DepotMultiBaseMultiLRUInput, LRUItem, stock_column


def pipeline_start(params: DepotMultiBaseMultiLRUInput) -> PipelineStart:
    """Where the table starts (`logistics_optim.pipeline_start`), by LRU, and
    `depot` and base name: at the pipelines of Model 3's `pipeline_start`."""
    if not any(item.start_at_pipeline_mean for item in params.items):
        return no_start({item.item_name: item.existing_quantity for item in params.items})
    depot_time = params.transit_time_base_to_depot
    items = []
    for item in params.items:
        held = item.existing_quantity
        means = {DEPOT: rounded_sum([base.demand_rate for base in item.bases]) * (depot_time + item.repair_turnaround_time)}
        means |= {base.base_name: base.demand_rate * params.transit_time_depot_to_base for base in item.bases}
        items.append(
            ItemStart(
                item.item_name,
                on=item.start_at_pipeline_mean,
                means=means,
                unit_prices=dict.fromkeys(means, item.unit_price),
                held=held,
                max_stock_level=item.max_stock_level,
            )
        )
    return starting_stocks(items, params.cost_cap)


def _from_start(params: DepotMultiBaseMultiLRUInput, start: PipelineStart) -> DepotMultiBaseMultiLRUInput:
    """This input with the stock the table starts from as its existing quantity,
    and `cost_cap` less what that stock costs."""
    if not start.on:
        return params
    items = []
    for item in params.items:
        depot, *bases = start.stocks[item.item_name].values()
        held = [
            BaseStock(base_name=base.base_name, existing_quantity=stock)
            for base, stock in zip(item.bases, bases, strict=True)
        ]
        items.append(item.model_copy(update={"depot_existing_quantity": depot, "base_stocks": held}))
    return params.model_copy(update={"items": items, "cost_cap": params.cost_cap - start.cost})


def most_spares(params: DepotMultiBaseMultiLRUInput, item: LRUItem) -> int:
    """The spares at which the LRU's curve ends: its `max_stock_level`, or
    its existing quantity and the most that `cost_cap` alone would buy of it if
    that is fewer."""
    held = _held(item)
    affordable = params.cost_cap / item.unit_price + COST_CAP_TOLERANCE
    return item.max_stock_level if affordable >= item.max_stock_level - held else held + math.floor(affordable)


def _held(item: LRUItem) -> int:
    return sum(item.existing_quantity.values())


def _most_bought(params: DepotMultiBaseMultiLRUInput, item: LRUItem) -> int:
    return most_spares(params, item) - _held(item)


def as_model_3(params: DepotMultiBaseMultiLRUInput, item: LRUItem) -> DepotMultiBaseSingleLRUInput:
    """One LRU as Model 3's input, its cost cap that of buying up to
    `most_spares`, without `number_of_systems`: the availability is not
    Model 3's. Its existing quantity is no part of it: Model 3's functions take
    that as `least_stocks`."""
    # Model 3 takes no cap of 0: for no spares, one that buys none
    spares = _most_bought(params, item) or 0.5
    return DepotMultiBaseSingleLRUInput(
        item_name=item.item_name,
        unit_price=item.unit_price,
        repair_turnaround_time=item.repair_turnaround_time,
        transit_time_base_to_depot=params.transit_time_base_to_depot,
        transit_time_depot_to_base=params.transit_time_depot_to_base,
        bases=item.bases,
        cost_cap=min(params.cost_cap, item.unit_price * spares),
        approximation=params.approximation,
    )


def pipeline_means(params: DepotMultiBaseMultiLRUInput) -> dict[str, float]:
    """The largest mean of each LRU's pipeline at the depot and at each base
    (Model 3's `pipeline_means`), by LRU and place."""
    return {
        f"{item.item_name} at {'the depot' if place == DEPOT else place}": mean
        for item in params.items
        for place, mean in model_3.pipeline_means(as_model_3(params, item)).items()
    }


def check_computable(params: DepotMultiBaseMultiLRUInput, *, raised_precision: bool = False) -> None:
    """`ValueError`, naming the LRU and the depot or base, if one of the
    pipelines cannot be tabulated (`check_pipelines_computable`)."""
    check_pipelines_computable(pipeline_means(params), raised_precision=raised_precision)


def item_curves(
    params: DepotMultiBaseMultiLRUInput, *, raised_precision: bool = False
) -> Iterator[tuple[LRUItem, DepotMultiBaseSingleLRUInput, pd.DataFrame]]:
    """Each LRU in turn, as Model 3's input, with Model 3's
    `analytic_efficient_curve` for it from its existing quantity; `ValueError`
    before any of them is computed if one cannot be."""
    check_computable(params, raised_precision=raised_precision)
    for item in params.items:
        alone = as_model_3(params, item)
        curve = model_3.analytic_efficient_curve(
            alone, raised_precision=raised_precision, least_stocks=item.existing_quantity
        )
        yield item, alone, curve


def total_efficient_curve(
    curves: Mapping[str, pd.DataFrame],
    cost_cap: float,
    number_of_systems: int | None = None,
    *,
    allowances: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Section 3.6: the total efficient curve from each LRU's own, by name.

    A curve is a table in the shape of Model 3's `efficient_curve` (index
    `total_stock`; `cumulative_cost`, `expected_backorders`, `efficient`
    and a `stock_level_<location>` column per location, the same in every
    one), computed or simulated. Only its `efficient` rows are used: from
    one to the next is a segment, bought as a whole. One row per step
    (index `step`), from the first row of every curve: each takes the
    steepest of the LRUs' next segments, of equally steep ones the first
    LRU's, and has the LRU (`item_purchased`), the segment's units
    (`units_purchased`) and its drop in expected backorders per cost
    (`marginal_value`), then `cumulative_cost` and `expected_backorders`,
    the LRUs' own values at their stocks there added up, and
    `stock_level_<item>_<location>` for every LRU and location. It ends
    where the next step would cost more than `cost_cap`, or every curve is
    at its end. With `number_of_systems`, also `availability`, after
    `expected_backorders`: the Aircraft Availability Model's product over
    the LRUs (`aircraft_availability`).

    A step may take the total past `cost_cap` by Model 3's allowance on its
    cap, `COST_CAP_TOLERANCE` spares at the segment's price per spare, and
    by the rounding of the curves' costs. With `allowances`, by curve name,
    by that curve's allowance instead, and the index is not read: a curve
    whose index counts no spares, as Model 5's, has no `units_purchased`."""
    if cost_cap <= 0:
        raise ValueError("cost_cap must be positive")
    if not curves:
        raise ValueError("curves must not be empty")
    names = list(curves)
    efficient = [curve[curve["efficient"].astype(bool)] for curve in curves.values()]
    units = [curve.index.tolist() for curve in efficient]
    cost = [curve["cumulative_cost"].tolist() for curve in efficient]
    backorders = [curve["expected_backorders"].astype(float).tolist() for curve in efficient]
    used_up = -math.inf
    quotients = [
        [(b[k] - b[k + 1]) / (c[k + 1] - c[k]) for k in range(len(c) - 1)] + [used_up]
        for b, c in zip(backorders, cost, strict=True)
    ]

    reached = [0] * len(names)
    current_cost, current = [c[0] for c in cost], [b[0] for b in backorders]
    rows = [(None, 0, math.nan, rounded_sum(current_cost), rounded_sum(current))]
    path = [tuple(reached)]
    while True:
        best = max(range(len(names)), key=lambda j: quotients[j][reached[j]])
        k = reached[best]
        value = quotients[best][k]
        if value == used_up:
            break
        next_cost = [*current_cost]
        next_cost[best] = cost[best][k + 1]
        total_cost = rounded_sum(next_cost)
        if allowances is None:
            bought = units[best][k + 1] - units[best][k]
            # Model 3's allowance on its cap, in spares
            allowance = COST_CAP_TOLERANCE * (cost[best][k + 1] - cost[best][k]) / bought
        else:
            bought, allowance = None, allowances[names[best]]
        # and the rounding of each LRU's cost and of their sum
        allowance += len(names) * math.ulp(cost_cap)
        if total_cost - cost_cap > allowance:
            break
        reached[best] = k + 1
        current_cost = next_cost
        current[best] = backorders[best][k + 1]
        rows.append((names[best], bought, value, total_cost, rounded_sum(current)))
        path.append(tuple(reached))

    steps = pd.RangeIndex(len(rows), name="step")
    columns = ["item_purchased", "units_purchased", "marginal_value", "cumulative_cost", "expected_backorders"]
    table = pd.DataFrame(rows, columns=columns, index=steps)
    if allowances is not None:
        table = table.drop(columns="units_purchased")
    places = np.array(path)
    if number_of_systems is not None:
        by_item = {name: np.array(b)[places[:, j]] for j, (name, b) in enumerate(zip(names, backorders, strict=True))}
        insert_availability(table, aircraft_availability(pd.DataFrame(by_item, index=steps), number_of_systems))
    stock_columns, stocks = [], []
    for j, (name, curve) in enumerate(zip(names, efficient, strict=True)):
        stock = curve.filter(regex="^stock_level_")
        stock_columns += [stock_column(name, column.removeprefix("stock_level_")) for column in stock]
        stocks.append(stock.to_numpy()[places[:, j]])
    return pd.concat([table, pd.DataFrame(np.hstack(stocks), columns=stock_columns, index=steps)], axis=1)


def analytic_total_efficient_curve(params: DepotMultiBaseMultiLRUInput, *, raised_precision: bool = False) -> pd.DataFrame:
    """`total_efficient_curve` of the `item_curves`, at raised precision if
    asked; this is the model's core table. An LRU with
    `start_at_pipeline_mean` starts from `pipeline_start`'s stocks, which the
    costs and `cost_cap` count."""
    check_computable(params, raised_precision=raised_precision)
    start = pipeline_start(params)
    params = _from_start(params, start)
    curves = {item.item_name: curve for item, _, curve in item_curves(params, raised_precision=raised_precision)}
    return pay_for_start(total_efficient_curve(curves, params.cost_cap, params.number_of_systems), start.cost)


def _most_steps(params: DepotMultiBaseMultiLRUInput) -> float:
    levels = [as_work(_most_bought(params, item)) for item in params.items]
    return allocation_steps([item.unit_price for item in params.items], levels, params.cost_cap)


def table_rows(params: DepotMultiBaseMultiLRUInput, *, raised_precision: bool = False) -> int:
    """The most rows the core table can have, known without computing it:
    step 0 and, each step buying at least one spare, one for every spare
    above the stock it starts from within the curves' ends and `cost_cap`."""
    params = _from_start(params, pipeline_start(params))
    levels = sum(_most_bought(params, item) for item in params.items)
    steps = _most_steps(params)
    return min(levels, math.floor(steps)) + 1 if math.isfinite(steps) else levels + 1


def work(params: DepotMultiBaseMultiLRUInput, *, raised_precision: bool = False) -> float:
    """An upper bound, up to the constants measured for it, on the
    elementary steps of `precompute`, `analytic_total_efficient_curve` and
    `postcheck`, known without running them: Model 3's `work` for each LRU's
    curve twice, as `postcheck` computes it again, and Model 2's
    `allocation_work` for the steps over the LRUs, from the stock the table
    starts from."""
    params = _from_start(params, pipeline_start(params))
    curves = sum(
        model_3.work(as_model_3(params, item), raised_precision=raised_precision, least_stocks=item.existing_quantity)
        for item in params.items
    )
    return finite_or_inf(2 * curves + allocation_work(_most_steps(params), len(params.items)))


def precompute(raw: object, params: DepotMultiBaseMultiLRUInput, *, raised_precision: bool = False) -> list[Check]:
    """How this input's table will be computed, as a record: the LRUs'
    input paths and units per system, the stock the table starts from, on
    hand or at the pipelines' means (`start_checks`), the LRUs whose horizon
    ends their curve, the arithmetic and the bases' pipeline distribution.
    `ValueError` if it cannot be computed at all (`check_computable`)."""
    check_computable(params, raised_precision=raised_precision)
    raw_items = getattr(raw, "items", [])
    held = [_held(item) for item in params.items]
    start = pipeline_start(params)
    return [
        *(raw.path_checks() if raw_items else []),
        *(
            check
            for item in raw_items
            for check in pooled_units_checks(item.item_name, item.quantity_per_system, params.number_of_systems)
        ),
        *existing_quantity_checks(held, started=bool(start.on)),
        *start_checks(start),
        *_horizon_checks(_from_start(params, start)),
        *pipeline_precision_checks(
            pipeline_means(params),
            raised_precision=raised_precision,
            existing_quantity=any(held),
            started=bool(start.on),
            computed="Every pipeline's recursion and each LRU's expected backorders, added up over the bases,",
        ),
        model_3.approximation_check(params),
    ]


def _horizon_checks(params: DepotMultiBaseMultiLRUInput) -> list[Check]:
    ended = [
        item
        for item in params.items
        if params.cost_cap / item.unit_price + COST_CAP_TOLERANCE >= item.max_stock_level - _held(item) + 1
    ]
    if not ended:
        return []
    return [
        Check(
            "precompute",
            ", ".join(item.item_name for item in ended),
            "max_stock_level ends the curve of "
            + ", ".join(f"{item.item_name} at {item.max_stock_level}" for item in ended)
            + " spares, at the depot and the bases together, where cost_cap alone would buy more.",
            "No more spares than that are considered, even where the budget has room for them; a larger "
            "max_stock_level continues the curve.",
            "info",
        )
    ]


def postcheck(
    params: DepotMultiBaseMultiLRUInput, table: pd.DataFrame, *, raised_precision: bool = False
) -> list[Check]:
    """What the computed table shows that its reader has to know: Model 2's
    checks of an allocation's steps, the LRUs short where the availability
    is blank among them, and Model 3's findings on each LRU's own curve,
    computed again for them, under the LRU's name."""
    started = bool((start := pipeline_start(params)).on)
    params = _from_start(params, start)
    findings: list[Check] = []
    short = []
    for item, alone, curve in item_curves(params, raised_precision=raised_precision):
        found = model_3.postcheck_findings(alone, curve)
        empty = model_3.empty_findings(alone, curve)
        if found or empty:
            checks = rounding_checks(
                found, curve, in_decimal=raised_precision, empty=empty, existing_quantity=started or _held(item) > 0
            )
            findings += [replace(check, item=item.item_name) for check in checks]
        if params.number_of_systems and curve["expected_backorders"].iloc[0] > params.number_of_systems:
            short.append(item.item_name)
    held = started or any(_held(item) for item in params.items)
    in_range = allocation_range_checks(table, raised_precision=raised_precision, existing_quantity=held)
    if any(check.level == "warning" for check in findings):
        in_range = [check for check in in_range if check.level == "warning"]
    return [*in_range, *undefined_availability_checks(table, ", ".join(short) or "all items"), *findings]
