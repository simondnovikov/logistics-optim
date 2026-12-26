"""Model 2 per-item tables and marginal allocation algorithm.

Reference: Svanberg, Section 2,
equations (2.1)-(2.11), Steps 0-2 of the Marginal Allocation Algorithm.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal, localcontext
from typing import NamedTuple

import numpy as np
import pandas as pd

from ...availability import (
    aircraft_availability,
    insert_availability,
    pooled_units_checks,
)
from ...checks import Check, out_of_range
from ...pipeline_start import (
    ItemStart,
    PipelineStart,
    no_start,
    pay_for_start,
    start_checks,
    starting_stocks,
)
from ...precision import DECIMAL_DIGITS, decimal_context, rounded_sum
from ..single_site_single_lru.compute import (
    as_work,
    backorder_tables,
    basket_for_target,  # noqa: F401 - re-exported, generic over table shape
    check_computable,
    finite_or_inf,
    tables_work,
)
from ..single_site_single_lru.compute import (
    basket_for_availability_targets as _basket_for_availability_targets,
)
from ..single_site_single_lru.compute import precompute as _item_precompute
from ..single_site_single_lru.schema import SingleSiteSingleLRUInput
from .schema import LRUItem, SingleSiteMultiLRUInput


def _as_model_1(item: LRUItem) -> SingleSiteSingleLRUInput:
    return SingleSiteSingleLRUInput(
        demand_rate=item.demand_rate,
        repair_turnaround_time=item.repair_turnaround_time,
        unit_price=item.unit_price,
        max_stock_level=item.max_stock_level,
        item_name=item.item_name,
    )


def _start(params: SingleSiteMultiLRUInput) -> PipelineStart:
    if not any(item.start_at_pipeline_mean for item in params.items):
        return no_start({item.item_name: {item.item_name: item.existing_quantity} for item in params.items})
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
            for item in params.items
        ],
        params.cost_cap,
    )


def _from_start(params: SingleSiteMultiLRUInput) -> tuple[SingleSiteMultiLRUInput, float]:
    """This input with the stock the table starts from as its existing quantity
    and `cost_cap` less what that stock costs, and that cost."""
    start = _start(params)
    if not start.on:
        return params, 0.0
    items = [
        item.model_copy(update={"existing_quantity": start.stocks[item.item_name][item.item_name]})
        for item in params.items
    ]
    return params.model_copy(update={"items": items, "cost_cap": params.cost_cap - start.cost}), start.cost


def table_rows(params: SingleSiteMultiLRUInput, *, raised_precision: bool = False) -> int:
    """The most rows `analytic_efficient_solutions` can have, known without
    computing it (`allocation_rows` over the levels above the stock it starts from)."""
    params, _ = _from_start(params)
    return allocation_rows([item.unit_price for item in params.items], _levels_to_buy(params), params.cost_cap)


def _levels_to_buy(params: SingleSiteMultiLRUInput) -> list[int]:
    return [item.max_stock_level - item.existing_quantity for item in params.items]


def allocation_rows(prices: list[float], levels: list[int], cost_cap: float) -> int:
    """The most rows `efficient_solutions` can have over tables of `levels`
    stock levels past the first, at `prices`: step 0 and one row per step, at
    most one step per level and at most `allocation_steps` under the cost cap."""
    steps = allocation_steps(prices, [as_work(level) for level in levels], cost_cap)
    return min(sum(levels), math.floor(steps)) + 1 if math.isfinite(steps) else sum(levels) + 1


# The work of one step of the marginal allocation, and of each item's quotient,
# expected backorders and stock within it, in the unit of Model 1's `work`; a quotient of `Decimal`s
# costs `DECIMAL_QUOTIENT_WORK`
STEP_WORK = 3.0
QUOTIENT_WORK = 0.5
DECIMAL_QUOTIENT_WORK = 0.6
# and of a run however small
RUN_WORK = 1000.0


def allocation_work(steps: float, items: int, *, in_decimal: bool = False) -> float:
    """The work of `efficient_solutions` taking `steps` steps over `items`
    item tables (of `Decimal`s if `in_decimal`): every step compares the
    quotients of the items (or, in doubles, sorts them once,
    within the same bound), adds up their expected backorders and writes every
    item's stock."""
    return steps * (STEP_WORK + (DECIMAL_QUOTIENT_WORK if in_decimal else QUOTIENT_WORK) * items)


def _units_within(budget: float, price: float, level: float) -> float:
    quotient = budget / price
    if quotient >= level:
        return level
    return float(math.floor(quotient)) if 0 < quotient < math.inf else 0.0


def allocation_steps(prices: list[float], levels: list[float], cost_cap: float) -> float:
    """At most how many steps `efficient_solutions` takes over tables of
    `levels` stock levels past 0, at `prices`. Each step buys one unit and
    every step but the last ends below `cost_cap`, so all but the last buy
    no more units than the cap pays for when the cheapest are bought first;
    and no more than the tables hold."""
    return min(sum_over_states(prices, levels, cost_cap, (1.0, 0.0, 0.0)) - 1, sum(levels) + 1)


def sum_over_states(
    prices: list[float], levels: list[float], budget: float, polynomial: tuple[float, float, float]
) -> float:
    """An upper bound on a + b B + c B^2 (`polynomial`, none of them
    negative) summed over the states of a sequence of one-unit purchases
    of items at `prices`, each at most its `levels`, made while the cost is
    within `budget`, B being the budget left at a state (0 if none). The
    state after k purchases has bought k units, so it has at most `budget`
    less the k cheapest units' cost left; that sum is taken cheapest first,
    in closed form per price, plus two states with nothing left: the one
    crossing `budget`, and one within a rounding tolerance of it."""
    a, b, c = polynomial

    def terms(*pairs: tuple[float, float]) -> float:
        # a zero coefficient contributes nothing, even where its factor overflows to infinity
        return sum(coefficient * value for coefficient, value in pairs if coefficient)

    def at(left: float) -> float:
        return terms((a, 1.0), (b, left), (c, left * left))

    total, left = 0.0, budget
    for price, level in sorted(zip(prices, levels, strict=True)):
        units = _units_within(left, price, level)
        if units > 0:
            # the states before each of these purchases, the last of them with `last` left
            last = left - price * (units - 1)
            total += terms(
                (a, units),
                (b, units * last + price * units * (units - 1) / 2),
                (c, units * last * last + last * price * units * (units - 1) + price * price * (units - 1) * units * (2 * units - 1) / 6),
            )
            left -= price * units
        if units < level or not left > 0:
            break
    return total + at(max(left, 0.0)) + 2 * at(0.0)


def work(params: SingleSiteMultiLRUInput, *, raised_precision: bool = False) -> float:
    """An upper bound, up to the constants measured for it, on the
    elementary steps `analytic_efficient_solutions(params,
    raised_precision=raised_precision)` takes, known without running it:
    Model 1's `tables_work` for the items' tables (one per distinct
    pipeline), and `allocation_work`
    for at most `allocation_steps` steps."""
    params, _ = _from_start(params)
    levels = [as_work(level) for level in _levels_to_buy(params)]
    tables = tables_work([_as_model_1(item) for item in params.items], raised_precision=raised_precision)
    steps = allocation_steps([item.unit_price for item in params.items], levels, params.cost_cap)
    return finite_or_inf(RUN_WORK + tables + allocation_work(steps, len(params.items), in_decimal=raised_precision))


def precompute(raw: object, params: SingleSiteMultiLRUInput, *, raised_precision: bool = False) -> list[Check]:
    """How this input's result will be computed, as a record: every item's
    Model 1 decision, the existing quantity it starts from (`existing_quantity_checks`),
    the start at the pipelines' means (`start_checks`), then how the total
    is taken. `ValueError` if an item cannot be computed at all."""
    raw_items = getattr(raw, "items", [None] * len(params.items))
    checks = [
        check
        for raw_item, item in zip(raw_items, params.items, strict=True)
        for check in _item_precompute(
            raw_item, _as_model_1(item), raised_precision=raised_precision, decimal_values=raised_precision
        )
    ]
    checks += [
        check
        for raw_item in getattr(raw, "items", [])
        for check in pooled_units_checks(raw_item.item_name, raw_item.quantity_per_system, params.number_of_systems)
    ]
    start = _start(params)
    checks += existing_quantity_checks((item.existing_quantity for item in params.items), started=bool(start.on))
    checks += start_checks(start)
    if raised_precision:
        total = Check(
            "precompute",
            "all items",
            "Raised precision was requested.",
            f"Every item table is computed in {DECIMAL_DIGITS}-digit arithmetic and the items' expected backorders "
            "are added up in that arithmetic, from the tables' unrounded values.",
            "info",
        )
    else:
        total = Check(
            "precompute",
            "all items",
            "No raised precision was requested.",
            "The total expected backorders are the sum of the items' own at each step, in double precision.",
            "info",
        )
    return [*checks, total]


def existing_quantity_checks(
    held: Iterable[int], costs: str = "cumulative_cost and cost_cap", *, started: bool = False
) -> list[Check]:
    """One `info` record where any existing quantity is above 0: where
    the table starts, and what `costs` count. `started`: some item starts at
    its pipeline's mean, which `start_checks` records."""
    total = sum(held)
    if not total:
        return []
    return [
        Check(
            "precompute",
            "all items",
            f"Spares already owned: {total:,} in all.",
            f"{'No' if started else 'The table starts from them, at a cumulative_cost of 0, and no'} row "
            f"holds less at any place. {costs} count what is bought above them.",
            "info",
        )
    ]


def postcheck(params: SingleSiteMultiLRUInput, table: pd.DataFrame, *, raised_precision: bool = False) -> list[Check]:
    """What the computed table shows that its reader has to know:
    `allocation_range_checks`, and the steps without an availability
    (`aircraft_availability`'s NaN)."""
    held = any(item.existing_quantity for item in params.items) or bool(_start(params).on)
    in_range = allocation_range_checks(table, raised_precision=raised_precision, existing_quantity=held)
    return in_range + undefined_availability_checks(table)


def allocation_range_checks(
    table: pd.DataFrame, *, raised_precision: bool, existing_quantity: bool = False
) -> list[Check]:
    """A total or a quotient below zero, a total that goes up, or an
    availability outside [0, 1], with what would remove it: not a lower
    cost_cap or max_stock_level where the table starts from `existing_quantity`,
    which neither moves."""
    bounds = {"expected_backorders": (0.0, None), "marginal_value": (0.0, None)}
    if "availability" in table.columns:
        bounds["availability"] = (0.0, 1.0)
    findings = out_of_range(table, bounds)
    rises = table["expected_backorders"].astype(float).diff() > 0
    if rises.any():
        findings.append(
            f"expected_backorders goes up at {int(rises.sum())} of {len(table) - 1} steps, the first at step "
            f"{rises.idxmax()}: a step with a negative quotient was taken."
        )
    return _range_checks(findings, raised_precision=raised_precision, existing_quantity=existing_quantity)


def _range_checks(findings: list[str], *, raised_precision: bool, existing_quantity: bool) -> list[Check]:
    if not findings:
        return [Check("postcheck", "all items", "Every value is within its valid range.", "", "info")]
    if raised_precision:
        decision = (
            "These steps lie below what the item tables' recursions resolve even in "
            f"{DECIMAL_DIGITS}-digit arithmetic. Computed without raised precision, the tables' rows are summed from "
            "their definitions, which resolve them; or read them as zero"
            f"{'' if existing_quantity else ', or lower cost_cap or max_stock_level'}."
        )
        return [Check("postcheck", "all items", finding, decision, "warning") for finding in findings]
    decision = (
        "This is rounding residue of double-precision arithmetic where the true value is close to its bound. "
        f"Computing this model at raised precision ({DECIMAL_DIGITS} digits) removes it up to the items' default "
        "max_stock_level."
    )
    return [Check("postcheck", "all items", finding, decision, "warning", True) for finding in findings]


def undefined_availability_checks(table: pd.DataFrame, items: str = "all items") -> list[Check]:
    """A `warning` about the steps of `table` whose availability is NaN,
    under the name `items`."""
    if "availability" not in table.columns or not table["availability"].isna().any():
        return []
    undefined = table["availability"].isna()
    return [
        Check(
            "postcheck",
            items,
            f"availability is blank in {int(undefined.sum())} of {len(table)} steps, the first at step "
            f"{undefined.idxmax()}: there some item's expected backorders exceed number_of_systems. The "
            "availability formula takes an item's expected backorders over number_of_systems as the "
            "probability that a system is missing it, which cannot exceed 1 (it takes one unit of each item on "
            "each system).",
            "These steps are given no availability, and no availability target is met at them. Buying "
            "stock of the items short there moves past them.",
            "warning",
        )
    ]


def item_tables(params: SingleSiteMultiLRUInput, *, raised_precision: bool = False) -> dict[str, pd.DataFrame]:
    """Each item's own Model 1-shaped backorder table (items are
    independent, so each is just Model 1 applied per item). `ValueError`,
    before any table is computed, if one of them cannot be. With
    `raised_precision`, every table is computed in decimal arithmetic and
    holds its unrounded `Decimal` values."""
    model_1_inputs = [_as_model_1(item) for item in params.items]
    for item in model_1_inputs:
        check_computable(item, raised_precision=raised_precision)
    tables = backorder_tables(model_1_inputs, raised_precision=raised_precision, decimal_values=raised_precision)
    return {item.item_name: table for item, table in zip(model_1_inputs, tables, strict=True)}


def least_levels(least_stocks: Mapping[str, int] | None, places: Iterable[str]) -> dict[str, int]:
    """The least stock at each of `places` (items, sites, ...), 0 where
    `least_stocks` gives none. `ValueError` for one it gives elsewhere, or
    below 0."""
    given = least_stocks or {}
    levels = {place: given.get(place, 0) for place in places}
    for place, stock in given.items():
        if place not in levels:
            raise ValueError(f"least_stocks names {place}, where this computation holds no stock")
        if stock < 0:
            raise ValueError(f"{place}: its least stock, {stock}, is below 0")
    return levels


def efficient_solutions(
    item_tables: dict[str, pd.DataFrame],
    cost_cap: float,
    number_of_systems: int | None = None,
    *,
    least_stocks: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """The Marginal Allocation Algorithm (Section 2.2, Steps 0-2).

    Takes per-item tables directly (not the schema) so the same algorithm
    works on analytic or simulated item tables. One row per step (index
    `step`): `item_purchased`, `marginal_value` (the canceled R_j(s_j)/c_j
    quotient), `cumulative_cost`, `expected_backorders`, and one
    `stock_level_<item_name>` column per item. Step 0 is the starting
    point: no stock, or the stocks of `least_stocks` by item name, which no
    step goes below. `cumulative_cost` and `cost_cap` count what is bought
    above them. With `number_of_systems`, also `availability`
    (`step_availability`), which the allocation does not use.

    Matches the paper's termination rule exactly: a step that pushes
    cumulative cost to/past `cost_cap` is still generated and included, then
    the algorithm stops. It also stops early if every item has exhausted its
    own tabulated `max_stock_level` before `cost_cap` is reached — increase
    that item's `max_stock_level` if more steps are needed.

    `expected_backorders` is the items' own expected backorders at the
    step's stock levels added up, (2.2), not the running total of Step 2,
    which subtracts a backorder probability per step and keeps the rounding
    of its first values: far down the list it has no digit left. The sum is
    taken in the arithmetic of the tables' values, doubles (rounded once)
    or `Decimal` from `item_tables(raised_precision=True)`; the returned
    table holds doubles either way.
    """
    if cost_cap <= 0:
        raise ValueError("cost_cap must be positive")
    if not item_tables:
        raise ValueError("item_tables must not be empty")
    least = least_levels(least_stocks, item_tables)
    for name, table in item_tables.items():
        if least[name] >= len(table):
            raise ValueError(f"{name}: its least stock, {least[name]}, is above its table's last, {len(table) - 1}")
    # an item's table from its least stock on is that of an item starting there
    allocation = marginal_allocation(
        [float(table["unit_price"].iloc[0]) for table in item_tables.values()],
        [table["backorder_prob"].to_numpy()[least[name] :] for name, table in item_tables.items()],
        [table["expected_backorders"].to_numpy()[least[name] :] for name, table in item_tables.items()],
        cost_cap,
    )
    table = pd.DataFrame(
        {
            "item_purchased": allocation.purchased_names(list(item_tables)),
            "marginal_value": allocation.marginal_value,
            "cumulative_cost": allocation.cumulative_cost,
            "expected_backorders": allocation.expected_backorders,
            **{f"stock_level_{name}": least[name] + allocation.stock[:, j] for j, name in enumerate(item_tables)},
        },
        index=pd.Index(np.arange(len(allocation.stock)), name="step"),
    )
    if number_of_systems is None:
        return table
    return insert_availability(table, step_availability(item_tables, table, number_of_systems))


def step_availability(item_tables: dict[str, pd.DataFrame], table: pd.DataFrame, number_of_systems: int) -> pd.Series:
    """The availability at each step of `table` (`efficient_solutions`'s):
    the Aircraft Availability Model's product over the items
    (`logistics_optim.availability.aircraft_availability`, one unit of each
    item per system) of the items' expected backorders at their stock
    levels in that step, read from `item_tables`."""
    backorders = pd.DataFrame(
        {
            name: item["expected_backorders"].loc[table[f"stock_level_{name}"]].to_numpy()
            for name, item in item_tables.items()
        },
        index=table.index,
    )
    return aircraft_availability(backorders, number_of_systems)


class Allocation(NamedTuple):
    """`marginal_allocation`'s steps, from the arrays' first row: the
    position of the item bought (-1 at step 0), its quotient, the cost, the
    expected backorders and, a row per step, every item's row of its arrays:
    its stock, where they start at no stock."""

    purchased: np.ndarray
    marginal_value: np.ndarray
    cumulative_cost: np.ndarray
    expected_backorders: np.ndarray
    stock: np.ndarray

    def purchased_names(self, names: Sequence[str]) -> np.ndarray:
        """The name of the item bought at each step, None at step 0."""
        return np.array([*names, None], dtype=object)[self.purchased]


# a sort finds the purchases sooner than a search at every step from about this many comparisons on, a step's being
# its items and what it takes whatever they are, as much as `STEP_COMPARISONS` items (measured on one machine, up to
# 160 items and 400 steps)
SORTED_FROM = 1500
STEP_COMPARISONS = 30


def _most_purchases(unit_price: Sequence[float], cost_cap: float) -> float:
    """No fewer than the steps `cost_cap` allows: the units of the cheapest
    item in it, with room for the rounding of their cost."""
    return cost_cap / min(unit_price) * (1 + 1e-6) + 2


# a quotient, a cost or a total beyond the range of a double is infinite
@np.errstate(over="ignore")
def marginal_allocation(
    unit_price: Sequence[float],
    backorder_prob: Sequence[np.ndarray],
    expected_backorders: Sequence[np.ndarray],
    cost_cap: float,
) -> Allocation:
    """`efficient_solutions`' algorithm on arrays: each item's price, R_j
    and EBO_j by stock level, in the arithmetic of the tables' values. The
    purchases are found one by one (`_purchases_in_turn`) from `Decimal`s
    and where there are few quotients to compare, and else by a sort
    (`_sorted_purchases`), which finds the same ones."""
    in_decimal = isinstance(backorder_prob[0][0], Decimal)
    most = min(_most_purchases(unit_price, cost_cap), sum(map(len, backorder_prob)))
    in_turn = in_decimal or most * (len(unit_price) + STEP_COMPARISONS) < SORTED_FROM
    bought, level, values, costs = (_purchases_in_turn if in_turn else _sorted_purchases)(
        unit_price, backorder_prob, cost_cap
    )
    current = [ebo[0] for ebo in expected_backorders]
    with localcontext(decimal_context()):
        backorders = [rounded_sum(current)]
        for item, stock in zip(bought.tolist(), level.tolist(), strict=True):
            current[item] = expected_backorders[item][stock]
            backorders.append(rounded_sum(current))
    stocks = np.zeros((len(bought) + 1, len(unit_price)), dtype=int)
    stocks[np.arange(1, len(stocks)), bought] = 1
    return Allocation(
        np.concatenate([[-1], bought]),
        np.concatenate([[math.nan], values]),
        costs,
        np.array(backorders, dtype=float),
        np.cumsum(stocks, axis=0, out=stocks),
    )


def _sorted_purchases(
    unit_price: Sequence[float], backorder_prob: Sequence[np.ndarray], cost_cap: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The item bought at each step, its stock then, its quotient, and the
    cost from step 0 on, as `_purchases_in_turn` finds them, in doubles.

    An item's quotients R_j(s) / c_j fall with its stock, so buying the
    largest at every step is taking all of them in descending order, of
    equal ones the first item's first. Where one rises, it is larger than
    the one before it, which was the largest of all when it was bought: it
    is bought right after it, so it is sorted as equal to it, by the least
    of its item's quotients so far."""
    rows = np.array([len(r) for r in backorder_prob])
    ends = rows.cumsum()
    item = np.arange(len(rows)).repeat(rows)
    price = np.array(unit_price, dtype=float)[item]
    quotients = np.concatenate(backorder_prob) / price
    keys = quotients.copy()
    # nothing is bought at the last row of a table
    keys[ends - 1] = -math.inf
    rises = (keys[1:] > keys[:-1]) & (item[1:] == item[:-1])
    if rises.any():
        for own in np.split(keys, ends[:-1]):
            np.minimum.accumulate(own, out=own)
    most = _most_purchases(unit_price, cost_cap)
    if most < len(keys):
        candidates = np.flatnonzero(keys >= -np.partition(-keys, int(most))[int(most)])
        order = candidates[(-keys[candidates]).argsort(kind="stable")]
    else:
        order = (-keys).argsort(kind="stable")
    order = order[keys[order] > -math.inf]
    costs = np.concatenate([[0.0], price[order]]).cumsum()
    # up to the step that reaches the cap
    order = order[: costs.searchsorted(cost_cap)]
    bought = item[order]
    return bought, order - (ends - rows)[bought] + 1, quotients[order], costs[: len(order) + 1]


def _purchases_in_turn(
    unit_price: Sequence[float], backorder_prob: Sequence[np.ndarray], cost_cap: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The item bought at each step, the one with the largest quotient at
    its stock, its stock then, that quotient, and the cost from step 0 on."""
    items = range(len(unit_price))
    number = Decimal if isinstance(backorder_prob[0][0], Decimal) else float
    divisor = [number(price) for price in unit_price]
    backorder_prob = [r.tolist() for r in backorder_prob]
    level = [0] * len(items)
    # each item's quotient R_j(s_j) / c_j at its stock, below any other once its table is at its end
    used_up = -math.inf
    with localcontext(decimal_context()):
        quotients = [r[0] / d if len(r) > 1 else used_up for r, d in zip(backorder_prob, divisor, strict=True)]
        bought, levels, values, costs = [], [], [], [0.0]
        while costs[-1] < cost_cap:
            best = max(items, key=quotients.__getitem__)
            value = quotients[best]
            if value == used_up:
                break
            level[best] += 1
            at = level[best]
            quotients[best] = (
                backorder_prob[best][at] / divisor[best] if at < len(backorder_prob[best]) - 1 else used_up
            )
            bought.append(best)
            levels.append(at)
            values.append(value)
            costs.append(costs[-1] + unit_price[best])
    return np.array(bought, dtype=int), np.array(levels, dtype=int), np.array(values, dtype=float), np.array(costs)


def analytic_efficient_solutions(params: SingleSiteMultiLRUInput, *, raised_precision: bool = False) -> pd.DataFrame:
    """`efficient_solutions` of the `item_tables`, from the items' existing
    quantity, or with `start_at_pipeline_mean` their pipelines' means, that
    stock bought first, at raised precision if asked."""
    params, start_cost = _from_start(params)
    table = efficient_solutions(
        item_tables(params, raised_precision=raised_precision),
        params.cost_cap,
        params.number_of_systems,
        least_stocks={item.item_name: item.existing_quantity for item in params.items},
    )
    return pay_for_start(table, start_cost)


def optimal_solution(table: pd.DataFrame, backorder_cost: float) -> pd.Series:
    """Proposition 2.1/2.2: the efficient solution for a cost-per-grounded-
    aircraft `q`. The marginal quotient sequence is non-increasing across
    steps (each item's own quotients decrease, and every step picks the
    current maximum), so this is the last step whose canceled quotient was
    still >= 1/q.
    """
    if backorder_cost <= 0:
        raise ValueError("backorder_cost (q) must be positive")
    threshold = 1 / backorder_cost
    eligible = table[table["marginal_value"] >= threshold]
    if eligible.empty:
        return table.iloc[0]
    return eligible.iloc[-1]


def basket_for_availability_targets(table: pd.DataFrame, availability_targets: list[float]) -> pd.DataFrame:
    """Model 1's function of the same name on the `availability` column of
    `efficient_solutions`, with the output's `stock_level` column renamed to
    `step` — Model 2 doesn't have a single scalar stock level (see the
    per-item `stock_level_<item_name>` columns on `table` instead).

    For each target this is the first step of the source's allocation, which
    minimizes total expected backorders, that reaches it, not the cheapest
    stock that does: the availability is the Aircraft Availability Model's
    (O'Malley 1983), not the source's measure, and a model that allocates
    by that availability itself can reach the same target for less."""
    baskets = _basket_for_availability_targets(table, availability_targets)
    return baskets.rename(columns={"stock_level": "step"})
