"""Starting a table at the mean of each pipeline instead of at the existing
quantity or none: the raw inputs' `start_at_pipeline_mean`, off by default.

With it on for an item, the table starts from a stock, at every place that
holds the item, of the mean number of units in that place's pipeline,
rounded down, or of the existing quantity where that is more. The stock added is
bought: every row's cumulative cost counts it, and so do the limits on that
cost. A model says which pipelines its places have (`ItemStart`), and
computes from the stocks that `starting_stocks` gives.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .checks import Check
from .precision import rounded_sum

FIELD = "start_at_pipeline_mean"

# the column's description, the same in every model that has it
START_DESCRIPTION = (
    "TRUE to start from a stock of this item, at every place that holds it, of the mean number of units in that "
    "place's pipeline, rounded down (or of the existing quantity where that is more). That stock is bought, and "
    "solutions with less are left out. FALSE to start from the existing quantity, or none."
)


@dataclass(frozen=True)
class ItemStart:
    """One item as `starting_stocks` takes it. `on` is its
    `start_at_pipeline_mean`; `means`, `unit_prices` and `held` are by place:
    the mean of the pipeline there, the price of a spare and the existing
    quantity (none where a place is left out). `max_stock_level` is the most
    spares of the item in all, `max_item_cost` the most to buy of it; None
    where the model has no such limit."""

    name: str
    on: bool
    means: Mapping[str, float]
    unit_prices: Mapping[str, float]
    held: Mapping[str, int] = field(default_factory=dict)
    max_stock_level: int | None = None
    max_item_cost: float | None = None


@dataclass(frozen=True)
class PipelineStart:
    """Where a table starts: `stocks` by item and place, the existing quantity
    of an item that does not start at its pipelines' means; `costs` by item
    of what is bought for the start, `cost` in all and `spares` how many;
    `on`, the items that do start there; and `beyond`, a finding and a
    decision per limit that some start does not fit in."""

    stocks: Mapping[str, Mapping[str, int]]
    costs: dict[str, float]
    cost: float
    spares: int
    on: tuple[str, ...]
    beyond: tuple[tuple[str, str], ...]


def starting_stocks(items: Sequence[ItemStart], cost_cap: float | None = None) -> PipelineStart:
    """Where the table of these items starts. An item whose start is above
    its `max_stock_level`, or costs more than its `max_item_cost`, starts
    from its existing quantity instead; where the others' starts together cost
    `cost_cap` or more, every item does."""
    stocks = {item.name: {place: item.held.get(place, 0) for place in item.means} for item in items}
    costs = dict.fromkeys(stocks, 0.0)
    started: dict[str, dict[str, float]] = {}
    above, dear, beyond = [], [], []
    for item in items:
        if not item.on:
            continue
        start = {place: max(stock, _rounded_down(item.means[place])) for place, stock in stocks[item.name].items()}
        cost = rounded_sum(
            [float(start[place] - stock) * item.unit_prices[place] for place, stock in stocks[item.name].items()]
        )
        if item.max_stock_level is not None and sum(start.values()) > item.max_stock_level:
            above.append(f"{item.name}'s, {_count(sum(start.values()))}, is above {item.max_stock_level:,}")
        elif item.max_item_cost is not None and cost > item.max_item_cost:
            dear.append(f"{item.name}'s costs {cost:,.15g}, more than {item.max_item_cost:,.15g}")
        else:
            started[item.name], costs[item.name] = start, cost
    for limit, found in (("max_stock_level", above), ("max_item_cost", dear)):
        if found:
            which = "That item starts" if len(found) == 1 else f"Those {len(found)} items start"
            beyond.append(
                (
                    f"A starting stock at the pipeline mean is beyond the item's {limit}: {found[0]}"
                    + (f", and so for {len(found) - 1} more." if len(found) > 1 else "."),
                    f"{which} from the existing quantity, or none, as with {FIELD} FALSE; a higher {limit} makes room.",
                )
            )
    total = rounded_sum([costs[name] for name in started]) if started else 0.0
    if started and cost_cap is not None and total >= cost_cap:
        beyond.append(
            (
                f"The starting stock at the pipeline means costs {total:,.15g} of a cost_cap of {cost_cap:,.15g}.",
                f"The table starts from the existing quantity, or none, as with {FIELD} FALSE; "
                + "a higher cost_cap makes room.",
            )
        )
        started, costs, total = {}, dict.fromkeys(costs, 0.0), 0.0
    spares = sum(sum(start.values()) - sum(stocks[name].values()) for name, start in started.items())
    return PipelineStart(stocks | started, costs, total, spares, tuple(started), tuple(beyond))


def no_start(held: Mapping[str, Mapping[str, int]]) -> PipelineStart:
    """What `starting_stocks` gives where every item's option is off, from
    the existing quantity by item and place: for an estimate that must be quick
    on thousands of items."""
    return PipelineStart(dict(held), dict.fromkeys(held, 0.0), 0.0, 0, (), ())


def items_start(items: Sequence[Any], cost_cap: float) -> PipelineStart:
    """Where the table of many items at one site starts (Models 2 and 8), by item name: an item's one place has the
    item's own name, and the mean of its pipeline is its demand rate times its repair time."""
    if not any(item.start_at_pipeline_mean for item in items):
        return no_start({item.item_name: {item.item_name: item.existing_quantity} for item in items})
    return starting_stocks(
        [
            ItemStart(
                item.item_name,
                on=item.start_at_pipeline_mean,
                means={item.item_name: item.demand_rate * item.repair_turnaround_time},
                unit_prices={item.item_name: item.unit_price},
                held={item.item_name: item.existing_quantity},
                max_stock_level=item.max_stock_level,
            )
            for item in items
        ],
        cost_cap,
    )


def _rounded_down(mean: float) -> float:
    # an infinite mean, which every model refuses, is beyond any limit
    return math.floor(mean) if math.isfinite(mean) else math.inf


def _count(units: float) -> str:
    return f"{units:,} {'spare' if units == 1 else 'spares'}"


def start_checks(start: PipelineStart, item: str = "all items") -> list[Check]:
    """The precompute's records of the option, under the name `item`: a
    `warning` per limit that a start does not fit in, and one `info` record
    where the table starts at a pipeline mean."""
    checks = [Check("precompute", item, finding, decision, "warning") for finding, decision in start.beyond]
    if start.on:
        several = len(start.stocks) > 1
        checks.append(
            Check(
                "precompute",
                item,
                f"{FIELD} is on" + (f" for {len(start.on)} of {len(start.stocks)} items." if several else "."),
                f"{'For these items the' if several else 'The'} table starts at the mean number of units in the "
                "pipeline at each place, rounded down, or at the existing quantity where that is more. "
                f"{_count(start.spares)} {'is' if start.spares == 1 else 'are'} bought for the start, for "
                f"{start.cost:,.15g} in all, which cumulative_cost counts in every row. Solutions with less stock at "
                "any place are not listed"
                f"{', and one of them may reach a target for less' if start.spares else ''}.",
                "info",
            )
        )
    return checks


def pay_for_start(table: pd.DataFrame, cost: float) -> pd.DataFrame:
    """`table` with the `cost` of the starting stock added to its `cumulative_cost`."""
    return table.assign(cumulative_cost=table["cumulative_cost"] + cost) if cost else table


def after_start(params: Any, start: PipelineStart) -> tuple[Any, Mapping[str, int], float]:
    """What a model of one item computes a table from `start` with: its input
    with the option off and `cost_cap` less the cost of the start, the least
    stock at each place, and that cost, for `pay_for_start`. The input as it
    is where the item does not start at its pipelines' means."""
    stocks = start.stocks[params.item_name]
    if not start.on:
        return params, stocks, 0.0
    return without_start(params).model_copy(update={"cost_cap": params.cost_cap - start.cost}), stocks, start.cost


def items_after_start(params: Any, start: PipelineStart) -> Any:
    """The final input of many items at one site from their `items_start` on: the stock the table starts from is its
    items' existing quantity, and `cost_cap` is less by what that stock costs."""
    if not start.on:
        return params
    items = [
        item.model_copy(update={"existing_quantity": start.stocks[item.item_name][item.item_name]})
        for item in params.items
    ]
    return params.model_copy(update={"items": items, "cost_cap": params.cost_cap - start.cost})


def _rows(params: Any) -> list:
    """What the option is given on; nothing for a model that does not have it."""
    return [params] if FIELD in type(params).model_fields else getattr(params, "items", [])


def without_start(params: Any) -> Any:
    """A model's final input `params` with the option off on every item."""
    off = {FIELD: False}
    if FIELD in type(params).model_fields:
        return params.model_copy(update=off)
    return params.model_copy(update={"items": [item.model_copy(update=off) for item in params.items]})


def restart_below_start(
    params: Any, table: pd.DataFrame, availability_targets: Sequence[float]
) -> tuple[Any, Check] | None:
    """For any model's final input and its core table: where some stock was
    bought for the start and the table's first row already has an
    `availability` at or above one of the targets, so that less stock may
    meet it too, the input to compute again, with the option off on every
    item, and the `warning` that says so. None where no target is met there
    or it has no availability, although a target met further down may cost
    less without the option; where nothing was bought, since the table
    without the option is the same; and for a model that does not have the
    option."""
    if not any(getattr(row, FIELD) for row in _rows(params)) or "availability" not in table.columns:
        return None
    if not table["cumulative_cost"].iloc[0] > 0:
        return None
    first = float(table["availability"].iloc[0])
    met = [target for target in availability_targets if first >= target]
    if not met:
        return None
    return without_start(params), Check(
        "postcheck",
        "all items",
        f"With {FIELD} on, the table's first row already has an availability of {first:.6g}, at or above the target of "
        f"{min(met):.6g}: less stock may meet it.",
        f"The table is computed again with {FIELD} off, from the existing quantity, or none.",
        "warning",
    )
