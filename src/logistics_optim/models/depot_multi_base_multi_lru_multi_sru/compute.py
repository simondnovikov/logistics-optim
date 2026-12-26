"""Model 11: Model 5's efficient curve for each LRU family, and Model 10's
total efficient curve made from their segments, the steepest first.

Reference: Svanberg, Section 5.1, over Section 5's equations (5.1)-(5.6)
and Steps 1-3.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace

import pandas as pd

from ...availability import in_range_check, pooled_units_checks
from ...checks import Check
from ...pipeline_start import (
    ItemStart,
    PipelineStart,
    pay_for_start,
    start_checks,
    starting_stocks,
)
from ...precision import (
    check_pipelines_computable,
    pipeline_precision_checks,
    rounded_sum,
)
from ..depot_multi_base_multi_lru.compute import total_efficient_curve
from ..depot_multi_base_multi_lru.schema import BaseStock
from ..depot_multi_base_single_lru.schema import DEPOT
from ..depot_multi_base_single_lru_multi_sru import compute as model_5
from ..depot_multi_base_single_lru_multi_sru.schema import (
    DepotMultiBaseSingleLRUMultiSRUInput,
)
from ..single_base_multi_lru.compute import (
    allocation_range_checks,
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
from .schema import DepotMultiBaseMultiLRUMultiSRUInput, LRUItem, SRUStock


def pipeline_start(params: DepotMultiBaseMultiLRUMultiSRUInput) -> PipelineStart:
    """Where the table starts (`logistics_optim.pipeline_start`), by LRU, and
    `depot`, base and SRU name: at the pipelines of Model 5's
    `pipeline_start`."""
    depot_time = params.transit_time_base_to_depot
    items = []
    for item in params.items:
        time = depot_time + item.repair_turnaround_time_sru_in_stock
        means = {DEPOT: rounded_sum([base.demand_rate for base in item.bases]) * time}
        means |= {base.base_name: base.demand_rate * params.transit_time_depot_to_base for base in item.bases}
        prices = dict.fromkeys(means, item.unit_price)
        items.append(
            ItemStart(
                item.item_name,
                on=item.start_at_pipeline_mean,
                means=means | {sru.sru_name: sru.demand_rate * sru.repair_turnaround_time for sru in item.srus},
                unit_prices=prices | {sru.sru_name: sru.unit_price for sru in item.srus},
                held=item.existing_quantity,
                max_item_cost=item.max_item_cost,
            )
        )
    return starting_stocks(items, params.cost_cap)


def _from_start(
    params: DepotMultiBaseMultiLRUMultiSRUInput, start: PipelineStart
) -> DepotMultiBaseMultiLRUMultiSRUInput:
    """This input with the stock the table starts from as its existing quantity,
    and `cost_cap` and each `max_item_cost` less what that stock costs."""
    if not start.on:
        return params
    items = []
    for item in params.items:
        stocks = start.stocks[item.item_name]
        # Model 5 takes no cap of 0: for nothing more, one that buys nothing
        nothing = 0.5 * min(item.unit_price, *(sru.unit_price for sru in item.srus))
        changes = {
            "depot_existing_quantity": stocks[DEPOT],
            "base_stocks": [
                BaseStock(base_name=base.base_name, existing_quantity=stocks[base.base_name]) for base in item.bases
            ],
            "sru_stocks": [
                SRUStock(sru_name=sru.sru_name, existing_quantity=stocks[sru.sru_name]) for sru in item.srus
            ],
            "max_item_cost": item.max_item_cost - start.costs[item.item_name] or nothing,
        }
        items.append(item.model_copy(update=changes))
    return params.model_copy(update={"items": items, "cost_cap": params.cost_cap - start.cost})


def family_cost_cap(params: DepotMultiBaseMultiLRUMultiSRUInput, item: LRUItem) -> float:
    """The cap of the family's own curve: the least of `cost_cap` and its
    `max_item_cost`."""
    return min(params.cost_cap, item.max_item_cost)


def as_model_5(params: DepotMultiBaseMultiLRUMultiSRUInput, item: LRUItem) -> DepotMultiBaseSingleLRUMultiSRUInput:
    """One LRU family as Model 5's input: one price of a spare LRU at the
    depot and every base, its cost cap `family_cost_cap`, without
    `number_of_systems`: the availability is not Model 5's. Its existing
    quantity is no part of it: Model 5's functions take that as `least_stocks`."""
    return DepotMultiBaseSingleLRUMultiSRUInput(
        item_name=item.item_name,
        depot_unit_price=item.unit_price,
        repair_turnaround_time_sru_in_stock=item.repair_turnaround_time_sru_in_stock,
        transit_time_base_to_depot=params.transit_time_base_to_depot,
        transit_time_depot_to_base=params.transit_time_depot_to_base,
        bases=[
            {"base_name": base.base_name, "demand_rate": base.demand_rate, "unit_price": item.unit_price}
            for base in item.bases
        ],
        srus=item.srus,
        cost_cap=family_cost_cap(params, item),
    )


def pipeline_means(params: DepotMultiBaseMultiLRUMultiSRUInput) -> dict[str, float]:
    """The largest mean of each pipeline of every family (Model 5's
    `pipeline_means`), under names like `engine at the depot`, `engine at
    north` and `compressor of engine`."""
    means = {}
    for item in params.items:
        srus = {sru.sru_name for sru in item.srus}
        for place, mean in model_5.pipeline_means(as_model_5(params, item)).items():
            if place == DEPOT:
                name = f"{item.item_name} at the depot"
            elif place in srus:
                name = f"{place} of {item.item_name}"
            else:
                name = f"{item.item_name} at {place}"
            means[name] = mean
    return means


def check_computable(params: DepotMultiBaseMultiLRUMultiSRUInput, *, raised_precision: bool = False) -> None:
    """`ValueError`, naming the LRU and the depot, base or SRU, if one of
    the pipelines cannot be tabulated (`check_pipelines_computable`)."""
    check_pipelines_computable(pipeline_means(params), raised_precision=raised_precision)


def family_curves(
    params: DepotMultiBaseMultiLRUMultiSRUInput, *, raised_precision: bool = False
) -> Iterator[tuple[LRUItem, DepotMultiBaseSingleLRUMultiSRUInput, pd.DataFrame]]:
    """Each LRU family in turn, as Model 5's input, with Model 5's
    `analytic_efficient_curve` for it from its existing quantity; `ValueError`
    before any of them is computed if one cannot be."""
    check_computable(params, raised_precision=raised_precision)
    for item in params.items:
        alone = as_model_5(params, item)
        curve = model_5.analytic_efficient_curve(
            alone, raised_precision=raised_precision, least_stocks=item.existing_quantity
        )
        yield item, alone, curve


def efficient_rows(curve: pd.DataFrame) -> pd.DataFrame:
    """The rows of a family's curve that the total takes: its `efficient`
    rows, each with fewer expected backorders than every cheaper one kept.
    Of two at one cost the first, which has the fewest; a row lying on an
    edge of the hull within its tolerance, but with no fewer backorders
    than one before it, is left out, so that every segment costs more than
    0 and lowers the backorders."""
    rows = curve[curve["efficient"].astype(bool)]
    backorders = rows["expected_backorders"].astype(float)
    return rows[backorders < backorders.cummin().shift(fill_value=float("inf"))]


def analytic_total_efficient_curve(
    params: DepotMultiBaseMultiLRUMultiSRUInput, *, raised_precision: bool = False
) -> pd.DataFrame:
    """Model 10's `total_efficient_curve` of the families' `efficient_rows`,
    each step allowed past `cost_cap` by its family's Model 5
    `cost_cap_allowance`, at raised precision if asked; this is the model's
    core table. An LRU with `start_at_pipeline_mean` starts from
    `pipeline_start`'s stocks, which the costs, `cost_cap` and its
    `max_item_cost` count."""
    check_computable(params, raised_precision=raised_precision)
    start = pipeline_start(params)
    params = _from_start(params, start)
    curves, allowances = {}, {}
    for item, alone, curve in family_curves(params, raised_precision=raised_precision):
        curves[item.item_name] = efficient_rows(curve)
        allowances[item.item_name] = model_5.cost_cap_allowance(alone)
    table = total_efficient_curve(curves, params.cost_cap, params.number_of_systems, allowances=allowances)
    return pay_for_start(table, start.cost)


def table_rows(params: DepotMultiBaseMultiLRUMultiSRUInput, *, raised_precision: bool = False) -> int:
    """The most rows the core table can have: step 0 and, each step moving
    one family to its next row, one for every row past the first of each
    family's curve, of which Model 5's `table_rows` is a bound. `ValueError`
    where that refuses."""
    params = _from_start(params, pipeline_start(params))
    return 1 + sum(_curve_rows(params, item, raised_precision=raised_precision) - 1 for item in params.items)


def _curve_rows(params: DepotMultiBaseMultiLRUMultiSRUInput, item: LRUItem, *, raised_precision: bool) -> int:
    return model_5.table_rows(
        as_model_5(params, item), raised_precision=raised_precision, least_stocks=item.existing_quantity
    )


# In the unit of Model 1's `work`: Model 5's `postcheck` of a curve, per row of it and per curve
POSTCHECK_ROW_WORK = 5.0
POSTCHECK_WORK = 2000.0


def work(params: DepotMultiBaseMultiLRUMultiSRUInput, *, raised_precision: bool = False) -> float:
    """An upper bound, up to the constants measured for it, on the
    elementary steps of `precompute`, `analytic_total_efficient_curve` and
    `postcheck`, known without running them: Model 5's `work` for each
    family's curve twice, as `postcheck` computes it again, Model 5's
    `postcheck` of it, and Model 2's `allocation_work` for the steps over
    the families, at most `table_rows`. It computes what Model 5's `work`
    and `table_rows` compute, and raises where they raise, family by family
    until a curve's `work` is infinite: the bound is infinite then, whatever
    the rest. All from the stock the table starts from."""
    start = pipeline_start(params)
    params = _from_start(params, start)
    curves = rows = 0.0
    for item in params.items:
        alone = as_model_5(params, item)
        curves += model_5.work(
            alone, raised_precision=raised_precision, least_stocks=item.existing_quantity, started=bool(start.on)
        )
        if math.isinf(curves):
            return math.inf
        rows += as_work(_curve_rows(params, item, raised_precision=raised_precision))
    checks = POSTCHECK_WORK * len(params.items) + POSTCHECK_ROW_WORK * rows
    return finite_or_inf(2 * curves + checks + allocation_work(rows, len(params.items)))


def precompute(
    raw: object, params: DepotMultiBaseMultiLRUMultiSRUInput, *, raised_precision: bool = False
) -> list[Check]:
    """How this input's table will be computed, as a record: the LRUs' and
    SRUs' input paths, whether each family's SRUs' rates add up to its
    LRU's, the units per system, the costs taken by default, the existing
    quantity the table starts from, the start at the pipelines' means
    (`start_checks`), the families whose `max_item_cost` ends
    their curve, the arithmetic and the approximation. `ValueError` if it
    cannot be computed at all (`check_computable`)."""
    check_computable(params, raised_precision=raised_precision)
    raw_items = getattr(raw, "items", [])
    held = [sum(item.existing_quantity.values()) for item in params.items]
    start = pipeline_start(params)
    return [
        *(raw.path_checks() if raw_items else []),
        *(check for item in params.items for check in model_5.sru_rate_checks(as_model_5(params, item))),
        *(
            check
            for item in raw_items
            for check in pooled_units_checks(item.item_name, item.quantity_per_system, params.number_of_systems)
        ),
        *_default_checks(raw, params),
        *existing_quantity_checks(held, "cumulative_cost, cost_cap and max_item_cost", started=bool(start.on)),
        *start_checks(start),
        *_horizon_checks(params, start),
        *pipeline_precision_checks(
            pipeline_means(params),
            raised_precision=raised_precision,
            existing_quantity=any(held),
            started=bool(start.on),
            computed="Every family's SRU, depot and base recursions and its expected backorders, added up over the bases,",
        ),
        model_5.approximation_check(),
    ]


def _costs(items: list[LRUItem]) -> str:
    return ", ".join(f"{item.item_name} at {item.max_item_cost:,.15g}" for item in items)


def _default_checks(raw: object, params: DepotMultiBaseMultiLRUMultiSRUInput) -> list[Check]:
    raw_items = getattr(raw, "items", [])
    blank = {item.item_name for item in raw_items if item.max_item_cost is None}
    defaulted = [item for item in params.items if item.item_name in blank]
    checks = []
    if defaulted:
        names = ", ".join(item.item_name for item in defaulted)
        checks.append(
            Check(
                "precompute",
                names,
                f"No max_item_cost was given for {names}.",
                "Each is the cost of Model 1's default horizon of spare LRUs for that LRU's whole fleet's pipeline with "
                f"no stock anywhere, as Model 5 takes its cost_cap: {_costs(defaulted)}.",
                "info",
            )
        )
    if raw_items and raw.cost_cap is None:
        checks.append(
            Check(
                "precompute",
                "all",
                "No cost_cap was given.",
                f"cost_cap is {params.cost_cap:,.15g}: every LRU's max_item_cost added up, so that every family's curve "
                "is followed to its end.",
                "info",
            )
        )
    return checks


def _horizon_checks(params: DepotMultiBaseMultiLRUMultiSRUInput, start: PipelineStart) -> list[Check]:
    # what the LRU's cap leaves after its start, against what the budget leaves after every start
    ended = [
        item
        for item in params.items
        if item.max_item_cost - start.costs[item.item_name] < params.cost_cap - start.cost
    ]
    if not ended:
        return []
    return [
        Check(
            "precompute",
            ", ".join(item.item_name for item in ended),
            f"max_item_cost ends the curve of {_costs(ended)}, where cost_cap alone would allow more.",
            "No more than that is spent on the LRU and its SRUs together, even where the budget has room for more; a "
            "larger max_item_cost continues the curve.",
            "info",
        )
    ]


def postcheck(
    params: DepotMultiBaseMultiLRUMultiSRUInput, table: pd.DataFrame, *, raised_precision: bool = False
) -> list[Check]:
    """What the computed table shows that its reader has to know: Model 2's
    checks of an allocation's steps, the LRUs short where the availability
    is blank among them, and what Model 5's `postcheck` finds on each
    family's own curve, computed again for it, under the LRU's name."""
    started = bool((start := pipeline_start(params)).on)
    params = _from_start(params, start)
    findings: list[Check] = []
    short = []
    for item, alone, curve in family_curves(params, raised_precision=raised_precision):
        fine = in_range_check(curve, "all")
        checks = model_5.postcheck(
            alone, curve, raised_precision=raised_precision, least_stocks=item.existing_quantity
        )
        findings += [replace(check, item=item.item_name) for check in checks if check != fine]
        if params.number_of_systems and curve["expected_backorders"].iloc[0] > params.number_of_systems:
            short.append(item.item_name)
    held = started or any(any(item.existing_quantity.values()) for item in params.items)
    in_range = allocation_range_checks(table, raised_precision=raised_precision, existing_quantity=held)
    if any(check.level == "warning" for check in findings):
        in_range = [check for check in in_range if check.level == "warning"]
    return [*in_range, *undefined_availability_checks(table, ", ".join(short) or "all items"), *findings]
