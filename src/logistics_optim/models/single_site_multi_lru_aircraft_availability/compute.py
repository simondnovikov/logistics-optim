"""Model 8 per-item availability tables and the AAM shopping list.

Equation numbers are O'Malley's, The Aircraft Availability Model (1983).
"""

from __future__ import annotations

import heapq
import itertools
import math
import sys
from collections import defaultdict
from dataclasses import replace
from decimal import Decimal, localcontext
from typing import Any

import numpy as np
import pandas as pd

from ...availability import decimal_expm1, decimal_log1p, log_component_availability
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
from ..single_site_multi_lru.compute import allocation_steps
from ..single_site_single_lru.compute import (
    as_work,
    backorder_table,
    backorder_tables,
    check_computable,
    finite_or_inf,
    tables_work,
)
from ..single_site_single_lru.compute import (
    basket_for_availability_targets as _basket_for_availability_targets,
)
from ..single_site_single_lru.compute import postcheck as _item_postcheck
from ..single_site_single_lru.compute import precompute as _item_precompute
from ..single_site_single_lru.schema import SingleSiteSingleLRUInput
from .schema import AircraftAvailabilityInput, Item


def _as_model_1(item: Item, max_stock_level: int | None = None) -> SingleSiteSingleLRUInput:
    return SingleSiteSingleLRUInput(
        demand_rate=item.demand_rate,
        repair_turnaround_time=item.repair_turnaround_time,
        unit_price=item.unit_price,
        max_stock_level=item.max_stock_level if max_stock_level is None else max_stock_level,
        item_name=item.item_name,
    )


def pipeline_start(params: AircraftAvailabilityInput) -> PipelineStart:
    """Where the list starts (`logistics_optim.pipeline_start`), by item name."""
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


def _from_start(params: AircraftAvailabilityInput, start: PipelineStart) -> AircraftAvailabilityInput:
    """This input with the stock the list starts from as its existing quantity,
    and `cost_cap` less what that stock costs."""
    if not start.on:
        return params
    items = [
        item.model_copy(update={"existing_quantity": start.stocks[item.item_name][item.item_name]})
        for item in params.items
    ]
    return params.model_copy(update={"items": items, "cost_cap": params.cost_cap - start.cost})


def _exact_installed(params: AircraftAvailabilityInput) -> dict[str, Decimal]:
    sizes = {
        product_variant.product_variant_name: product_variant.number_of_systems
        for product_variant in params.product_variants
    }
    installed = dict.fromkeys((item.item_name for item in params.items), Decimal(0))
    with localcontext(decimal_context()):
        for a in params.applications:
            installed[a.item_name] = installed.get(a.item_name, Decimal(0)) + (
                a.quantity_per_system * Decimal(a.application_share) * sizes[a.product_variant_name]
            )
    return installed


def beyond_largest_double(params: AircraftAvailabilityInput) -> list[str]:
    """The fleet, the product variants' aircraft, the quantity_per_system and
    the installed units, one text each, that are beyond the largest double: in
    doubles they would overflow."""
    found = []
    if not _fits_a_double(params.number_of_systems):
        found.append(f"the fleet: {_text(Decimal(params.number_of_systems))} aircraft")
    sizes = {
        product_variant.product_variant_name: product_variant.number_of_systems
        for product_variant in params.product_variants
    }
    found += [f"{name}: {_text(Decimal(size))} aircraft" for name, size in sizes.items() if not _fits_a_double(size)]
    totals: dict[str, float] = defaultdict(float)
    for a in params.applications:
        if not _fits_a_double(a.quantity_per_system):
            found.append(
                f"{a.item_name} on {a.product_variant_name}: "
                f"quantity_per_system {_text(Decimal(a.quantity_per_system))}"
            )
            totals[a.item_name] = math.inf
        elif not _fits_a_double(sizes[a.product_variant_name]):
            # its installed units may still fit; counted exactly below
            totals[a.item_name] = math.inf
        else:
            totals[a.item_name] += (
                float(a.quantity_per_system) * a.application_share * float(sizes[a.product_variant_name])
            )
    # a sum that overflowed as doubles, counted exactly
    exact = _exact_installed(params) if any(math.isinf(total) for total in totals.values()) else {}
    found += [f"{name}: {_text(exact[name])} installed units" for name in exact if not math.isfinite(float(exact[name]))]
    return found


def _fits_a_double(value: int) -> bool:
    try:
        float(value)
    except OverflowError:
        return False
    return True


def installed_units(params: AircraftAvailabilityInput, *, in_decimal: bool = False) -> dict[str, Any]:
    """Each item's units installed over the fleet: the sum of
    quantity_per_system * application_share * number_of_systems over the
    product variants it is on, in `Decimal` if `in_decimal`. `ValueError` in
    doubles where the fleet, a product variant's aircraft, a
    quantity_per_system or a sum is `beyond_largest_double`."""
    if in_decimal:
        return _exact_installed(params)
    beyond = beyond_largest_double(params)
    if beyond:
        raise ValueError(
            "These are beyond the largest double: " + "; ".join(beyond) + ". Compute at raised precision: "
            "analytic_shopping_list does so by itself (runs_in_decimal), component_tables when given "
            "item_tables(params, raised_precision=True); call installed_units with in_decimal=True."
        )
    sizes = {
        product_variant.product_variant_name: product_variant.number_of_systems
        for product_variant in params.product_variants
    }
    installed = dict.fromkeys((item.item_name for item in params.items), 0.0)
    for a in params.applications:
        installed[a.item_name] += a.quantity_per_system * float(a.application_share) * sizes[a.product_variant_name]
    return installed


def _exact_use_factors(params: AircraftAvailabilityInput) -> dict[tuple[str, str], Decimal]:
    by_hour = {item.item_name for item in params.items if item.demand_per_operating_hour}
    factors = {(a.item_name, a.product_variant_name): Decimal(1) for a in params.applications}
    if not by_hour:
        return factors
    product_variants = {
        product_variant.product_variant_name: product_variant for product_variant in params.product_variants
    }
    installed: dict[str, Decimal] = defaultdict(Decimal)
    hours: dict[str, Decimal] = defaultdict(Decimal)
    with localcontext(decimal_context()):
        for a in params.applications:
            if a.item_name in by_hour:
                product_variant = product_variants[a.product_variant_name]
                units = a.quantity_per_system * Decimal(a.application_share) * product_variant.number_of_systems
                installed[a.item_name] += units
                hours[a.item_name] += units * Decimal(product_variant.operating_hours_per_system)
        for a in params.applications:
            if a.item_name in by_hour:
                factors[a.item_name, a.product_variant_name] = (
                    Decimal(product_variants[a.product_variant_name].operating_hours_per_system)
                    * installed[a.item_name]
                    / hours[a.item_name]
                )
    return factors


def _text(value: Any) -> str:
    """`value` to 6 significant digits: as a double where it is one, in the
    `Decimal`'s own form only beyond the range of doubles."""
    if isinstance(value, Decimal) and value != 0 and not sys.float_info.min <= abs(float(value)) <= sys.float_info.max:
        return f"{value.normalize(decimal_context()):.6g}"
    return f"{float(value):.6g}"


def beyond_doubles(factors: dict[tuple[str, str], Decimal]) -> dict[tuple[str, str], Decimal]:
    """The use factors that do not round to a normal, finite, positive double."""
    return {key: value for key, value in factors.items() if not sys.float_info.min <= float(value) <= sys.float_info.max}


def use_factors(params: AircraftAvailabilityInput, *, in_decimal: bool = False) -> dict[tuple[str, str], Any]:
    """The use factor of equation (2.3) per (item, product variant) the item is
    installed on. For an item with `demand_per_operating_hour`: the product variant's
    `operating_hours_per_system` over the average operating hours of the item's
    installed units (weighted by how many are installed on each product variant),
    so that the installed units' factors average 1. For any other item, 1:
    its removals do not follow operating hours (equation (2.1)).

    Computed in `Decimal`, where the sums of hours cannot overflow, and
    rounded to doubles unless `in_decimal`. `ValueError` for doubles when
    a factor is `beyond_doubles`: the model's own functions then compute
    the run at raised precision (`runs_in_decimal`)."""
    exact = _exact_use_factors(params)
    if in_decimal:
        return exact
    unusable = beyond_doubles(exact)
    if unusable:
        raise ValueError(
            "These use factors (equation 2.3) are beyond the range of doubles: "
            + "; ".join(
                f"{name} on {product_variant}: {_text(value)}" for (name, product_variant), value in unusable.items()
            )
            + ". Compute at raised precision: analytic_shopping_list does so by itself (runs_in_decimal), "
            "component_tables when given item_tables(params, raised_precision=True); call use_factors with "
            "in_decimal=True."
        )
    return {key: float(value) for key, value in exact.items()}


def runs_in_decimal(params: AircraftAvailabilityInput, *, raised_precision: bool = False) -> bool:
    """Whether the run is computed at raised precision: when it is asked
    for, when a use factor is `beyond_doubles`, or when the fleet, a
    product variant's aircraft, a quantity_per_system or an item's installed units are
    `beyond_largest_double`."""
    return raised_precision or bool(beyond_doubles(_exact_use_factors(params))) or bool(beyond_largest_double(params))


def _arithmetic(
    params: AircraftAvailabilityInput, raised_precision: bool
) -> tuple[bool, dict[str, Any], dict[tuple[str, str], Any], dict[tuple[str, str], Decimal]]:
    """Once per call: whether the run is in `Decimal`, the installed units
    and the use factors in that arithmetic, and the exact use factors."""
    exact = _exact_use_factors(params)
    in_decimal = raised_precision or bool(beyond_doubles(exact)) or bool(beyond_largest_double(params))
    factors = exact if in_decimal else {key: float(value) for key, value in exact.items()}
    return in_decimal, installed_units(params, in_decimal=in_decimal), factors, exact


def log_item_availability(
    params: AircraftAvailabilityInput,
    expected_backorders: dict[str, Any],
    *,
    in_decimal: bool = False,
    installed: dict[str, Any] | None = None,
    factors: dict[tuple[str, str], Any] | None = None,
) -> dict[str, Any]:
    """The natural logarithm of equation (2.2) for each item in
    `expected_backorders` (a value or an array of values per item): of the
    product variants' component availabilities (equation (2.4),
    `log_component_availability`) averaged with their number of aircraft
    as weights, 1 on a product variant the item is not installed on. An item on
    every aircraft of a single product variant keeps its component's logarithm as
    it is. Otherwise, with w the weights and l the logarithms, the mean is
    `1 + s`, s = sum w (exp(l) - 1), and its logarithm `ln(1 + s)` while
    s > -1/2, `ln(sum w exp(l))` as a log-sum-exp below, so that it keeps its digits near 1
    and near 0. `installed` and `factors` are computed when not given."""
    number = Decimal if in_decimal else float
    installed = installed_units(params, in_decimal=in_decimal) if installed is None else installed
    factors = use_factors(params, in_decimal=in_decimal) if factors is None else factors
    sizes = {
        product_variant.product_variant_name: product_variant.number_of_systems
        for product_variant in params.product_variants
    }
    fleet = params.number_of_systems
    by_item = defaultdict(list)
    for a in params.applications:
        by_item[a.item_name].append(a)
    log_availability = {}
    with localcontext(decimal_context()):
        for name, ebo in expected_backorders.items():
            uncarried = number(fleet - sum(sizes[a.product_variant_name] for a in by_item[name])) / fleet
            weights = [number(sizes[a.product_variant_name]) / fleet for a in by_item[name]]
            logs = [
                log_component_availability(
                    ebo,
                    installed[name],
                    a.quantity_per_system,
                    number(a.application_share),
                    factors[name, a.product_variant_name],
                )
                for a in by_item[name]
            ]
            log_availability[name] = _log_mean(uncarried, weights, logs, in_decimal)
    return log_availability


def _log_mean(rest: Any, weights: list, logs: list, in_decimal: bool) -> Any:
    if rest == 0 and len(logs) == 1:
        return logs[0]
    if in_decimal:
        return _decimal_log_mean(rest, weights, logs)
    with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
        shortfall = sum(w * np.expm1(log) for w, log in zip(weights, logs, strict=True))
        # near 0, ln of rest + sum w exp(l) as a log-sum-exp, so that a mean below the smallest double keeps its log
        log_terms = [np.log(w) + np.asarray(log, dtype=float) for w, log in zip(weights, logs, strict=True)]
        if rest > 0:
            log_terms.append(np.full(np.shape(log_terms[0]), math.log(rest)))
        log_top = np.maximum.reduce(np.broadcast_arrays(*log_terms))
        log_shift = np.where(np.isneginf(log_top), 0.0, log_top)
        log_near_0 = np.where(
            np.isneginf(log_top), -np.inf, log_shift + np.log(sum(np.exp(t - log_shift) for t in log_terms))
        )
        return np.where(shortfall > -0.5, np.log1p(shortfall), log_near_0)[()]


def _decimal_log_mean(rest: Decimal, weights: list[Decimal], logs: list) -> Any:
    scalar = not isinstance(logs[0], np.ndarray)
    logs = [np.atleast_1d(np.asarray(log, dtype=object)) for log in logs]
    expm1 = np.frompyfunc(decimal_expm1, 1, 1)
    shortfall = sum((w * expm1(log) for w, log in zip(weights, logs, strict=True)), Decimal(0))
    log_mean = np.frompyfunc(decimal_log1p, 1, 1)(shortfall)
    # near 0, ln of the mean as a log-sum-exp, as in doubles
    log_weights = [w.ln() for w in weights] + ([rest.ln()] if rest > 0 else [])
    for i in [i for i, value in enumerate(shortfall) if value <= Decimal("-0.5")]:
        log_terms = [w + log[i] for w, log in zip(log_weights, logs, strict=False)] + log_weights[len(logs) :]
        log_top = max(log_terms)
        if log_top == Decimal("-Infinity") or log_top.is_nan():
            log_mean[i] = log_top
        else:
            log_mean[i] = log_top + sum(((t - log_top).exp() for t in log_terms), Decimal(0)).ln()
    return log_mean[0] if scalar else log_mean


def log_availability_rate(log_component_availabilities: Any) -> Any:
    """The natural logarithm of equation (2.5), the availability rate: the
    sum of the items' logarithms, for the product of their availabilities."""
    return sum(log_component_availabilities)


def starting_backorders(params: AircraftAvailabilityInput, *, raised_precision: bool = False) -> dict[str, Any]:
    """Each item's expected backorders at its existing quantity, from Model 1's
    table up to that level (`Decimal` at raised precision)."""
    return {
        item.item_name: backorder_table(
            _as_model_1(item, item.existing_quantity),
            raised_precision=raised_precision,
            decimal_values=raised_precision,
        ).loc[item.existing_quantity, "expected_backorders"]
        for item in params.items
    }


def check_slots(
    params: AircraftAvailabilityInput,
    backorders: dict[str, Any],
    *,
    installed: dict[str, Any] | None = None,
    factors: dict[tuple[str, str], Any] | None = None,
) -> None:
    """`ValueError` where equation (2.4) is not a probability: an item
    whose use factor times expected backorders over installed units is
    above 1 on some product variant at the stock it starts from, its
    `existing_quantity` (`backorders`). Buying stock only lowers it."""
    in_decimal = isinstance(next(iter(backorders.values())), Decimal)
    installed = installed_units(params, in_decimal=in_decimal) if installed is None else installed
    factors = use_factors(params, in_decimal=in_decimal) if factors is None else factors
    stock = {item.item_name: item.existing_quantity for item in params.items}
    problems, refused = [], set()
    with localcontext(decimal_context()):
        for a in params.applications:
            name = a.item_name
            share = factors[name, a.product_variant_name] * backorders[name] / installed[name]
            if share > 1:
                refused.add(name)
                problems.append(
                    f"{name} on {a.product_variant_name}: at stock level {stock[name]}, U * EBO / T = {_text(share)} "
                    f"(use factor {_text(factors[name, a.product_variant_name])}, {_text(backorders[name])} expected "
                    f"backorders, {_text(installed[name])} installed units)"
                )
    if problems:
        off = any(item.item_name in refused and not item.start_at_pipeline_mean for item in params.items)
        start = pipeline_start(params)
        on = {item.item_name for item in params.items if item.start_at_pipeline_mean}
        # a start that a limit has no room for: its record is not returned with a refusal
        not_made = " ".join(part for limit in start.beyond for part in limit) if refused & on - set(start.on) else ""
        raise ValueError(
            "The product formula (O'Malley, eq. 2.4) needs the probability that an installed slot waits for a spare, "
            "U * EBO / T, to be at most 1, and it is above 1 for: "
            + "; ".join(problems)
            + ". More units are expected to be waiting than the product variant's share of the installed units. Raise "
            "existing_quantity, if that stock is owned, until it is at most 1, "
            + ("or start from a stock that is bought, with start_at_pipeline_mean, " if off else "")
            + "or check the demand rate, repair time, quantity_per_system and application_share."
            + (f" start_at_pipeline_mean is on, but not every start is made. {not_made}" if not_made else "")
        )


def item_tables(params: AircraftAvailabilityInput, *, raised_precision: bool = False) -> dict[str, pd.DataFrame]:
    """Each item's Model 1 backorder table, the EBO_{i,n} of Chapter 2,
    `Decimal` with `raised_precision`. `ValueError`, before any is
    computed, if one of them cannot be."""
    model_1_inputs = [_as_model_1(item) for item in params.items]
    for item in model_1_inputs:
        check_computable(item, raised_precision=raised_precision)
    tables = backorder_tables(model_1_inputs, raised_precision=raised_precision, decimal_values=raised_precision)
    return {item.item_name: table for item, table in zip(model_1_inputs, tables, strict=True)}


def component_tables(
    params: AircraftAvailabilityInput,
    item_tables: dict[str, pd.DataFrame],
    *,
    factors: dict[tuple[str, str], Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Per item, from its existing quantity up: `expected_backorders` and
    `log_component_availability` (the natural logarithm of the item's
    availability, equation (2.2), from `log_item_availability`) at each
    stock level, and `unit_price`, in the arithmetic of `item_tables`' values
    (`factors`, the use factors, in the same; computed when not given).
    `ValueError` (`check_slots`) before any is computed if one is not a
    probability."""
    first = next(iter(item_tables.values()))
    in_decimal = isinstance(first["expected_backorders"].iloc[0], Decimal)
    installed = installed_units(params, in_decimal=in_decimal)
    factors = use_factors(params, in_decimal=in_decimal) if factors is None else factors
    start = {item.item_name: item.existing_quantity for item in params.items}
    check_slots(
        params,
        {name: table.loc[start[name], "expected_backorders"] for name, table in item_tables.items()},
        installed=installed,
        factors=factors,
    )
    backorders = {
        name: table["expected_backorders"].loc[start[name] :].to_numpy(dtype=object if in_decimal else float)
        for name, table in item_tables.items()
    }
    log_availability = log_item_availability(
        params, backorders, in_decimal=in_decimal, installed=installed, factors=factors
    )
    return {
        name: pd.DataFrame(
            {
                "item": name,
                "expected_backorders": list(backorders[name]),
                "log_component_availability": list(log_availability[name]),
                "unit_price": table["unit_price"].iloc[0],
            },
            index=pd.RangeIndex(start[name], start[name] + len(backorders[name]), name="stock_level"),
        )
        for name, table in item_tables.items()
    }


def convexified_segments(log_availability: list, start: int) -> list[tuple[int, int, Any]]:
    """The units of one item as the shopping list buys them, from stock
    level `start`, whose ln q is `log_availability[0]`: a group of units
    (stock levels from, to) and its gain in ln q. Units are grouped where
    a later unit improves ln q more than an earlier one, as the source's
    Appendix C does, each unit of a group getting the group's geometric
    mean improvement factor: a group is the units between two vertices of
    ln q's upper concave hull. A run of zero availability from `start`
    (ln 0) is one group whose gain is infinite."""
    f = log_availability
    infinite = Decimal("Infinity") if isinstance(f[0], Decimal) else math.inf
    first = 0
    while first < len(f) and f[first] == -infinite:
        first += 1
    if first == len(f):
        return []
    segments = [(start, start + first, infinite)] if first else []
    hull = [first]
    for n in range(first + 1, len(f)):
        # the last vertex goes when the slope into it is below the slope out of it
        while len(hull) >= 2 and (f[hull[-1]] - f[hull[-2]]) * (n - hull[-1]) < (f[n] - f[hull[-1]]) * (
            hull[-1] - hull[-2]
        ):
            hull.pop()
        hull.append(n)
    return segments + [(start + a, start + b, f[b] - f[a]) for a, b in itertools.pairwise(hull)]


def shopping_list(component_tables: dict[str, pd.DataFrame], cost_cap: float) -> pd.DataFrame:
    """The AAM's shopping list (Chapter 3), from per-item tables shaped
    like `component_tables`' (so the same function runs on simulated
    ones).

    One row per purchase (index `step`), in decreasing sort value
    (equation (3.2)): `item_purchased`, `units_purchased` (more than 1 for
    a group, see `convexified_segments`),
    `sort_value`, `cumulative_cost`, `expected_backorders` (all items'),
    `log_availability` (equation (3.3) in logarithms: the sum of
    the items' ln q at the row's stock levels, added up afresh at every row,
    as the expected backorders are, since a running total keeps the
    rounding of its first terms; it is `log_availability_rate` at the row's stock
    levels; `-inf` while an item's q is 0), `availability` (its
    exponential, taken per row), and one `stock_level_<item_name>` column
    per item. The sort values are differences of ln q. Step 0 is the existing
    quantity. A step that takes the cumulative cost to or past `cost_cap` is
    the last; the list also ends when every item reaches its
    `max_stock_level`.

    Computed in the arithmetic of the tables' values (doubles, or `Decimal`
    from `item_tables(raised_precision=True)`); the returned table holds
    doubles either way.
    """
    if cost_cap <= 0:
        raise ValueError("cost_cap must be positive")
    if not component_tables:
        raise ValueError("component_tables must not be empty")
    with localcontext(decimal_context()):
        table = _shopping_list(component_tables, cost_cap)
    for column in ("sort_value", "expected_backorders", "log_availability", "availability"):
        table[column] = table[column].astype(float)
    return table


def _shopping_list(tables: dict[str, pd.DataFrame], cost_cap: float) -> pd.DataFrame:
    names = list(tables)
    in_decimal = isinstance(next(iter(tables.values()))["log_component_availability"].iloc[0], Decimal)
    unit_price = {name: float(table["unit_price"].iloc[0]) for name, table in tables.items()}
    divisor = {name: Decimal(price) if in_decimal else price for name, price in unit_price.items()}
    backorders = {name: dict(table["expected_backorders"].items()) for name, table in tables.items()}
    logs = {name: list(table["log_component_availability"]) for name, table in tables.items()}
    stock = {name: int(table.index[0]) for name, table in tables.items()}
    segments = {name: convexified_segments(logs[name], stock[name]) for name in names}

    # each item's ln q, the terms of the logarithm of equation (2.5)'s product, and its expected
    # backorders at its stock
    current_logs = [logs[name][0] for name in names]
    current_backorders = [backorders[name][stock[name]] for name in names]
    total_cost = 0.0

    def row(step: int, item: str | None, units: int, sort_value: Any) -> dict[str, Any]:
        log = rounded_sum(current_logs)
        return {
            "step": step,
            "item_purchased": item,
            "units_purchased": units,
            "sort_value": sort_value,
            "cumulative_cost": total_cost,
            "expected_backorders": rounded_sum(current_backorders),
            "log_availability": log,
            "availability": log.exp() if in_decimal else math.exp(log),
            **{f"stock_level_{name}": stock[name] for name in names},
        }

    def sort_value(name: str, segment: tuple[int, int, Any]) -> Any:
        low, high, gain = segment
        return gain / ((high - low) * divisor[name])

    rows = [row(0, None, 0, float("nan"))]
    heap = [(-sort_value(name, segments[name][0]), index, 0) for index, name in enumerate(names) if segments[name]]
    heapq.heapify(heap)
    while heap:
        negated, index, position = heapq.heappop(heap)
        name = names[index]
        low, high, _ = segments[name][position]
        stock[name] = high
        total_cost += (high - low) * unit_price[name]
        current_backorders[index] = backorders[name][high]
        current_logs[index] = logs[name][high - tables[name].index[0]]
        rows.append(row(len(rows), name, high - low, -negated))
        if position + 1 < len(segments[name]):
            heapq.heappush(heap, (-sort_value(name, segments[name][position + 1]), index, position + 1))
        if total_cost >= cost_cap:
            break
    return pd.DataFrame(rows).set_index("step")


def analytic_shopping_list(params: AircraftAvailabilityInput, *, raised_precision: bool = False) -> pd.DataFrame:
    """`shopping_list(component_tables(params, item_tables(params)), params.cost_cap)`,
    at raised precision if asked, or if a use factor, the fleet, a product
    variant's aircraft, a quantity_per_system or installed units are beyond the
    range of doubles (`runs_in_decimal`). An item with `start_at_pipeline_mean`
    starts from `pipeline_start`'s stock, which the costs and `cost_cap`
    count."""
    start = pipeline_start(params)
    params = _from_start(params, start)
    in_decimal, _, factors, _ = _arithmetic(params, raised_precision)
    tables = item_tables(params, raised_precision=in_decimal)
    table = shopping_list(component_tables(params, tables, factors=factors), params.cost_cap)
    return pay_for_start(table, start.cost)


def basket_for_availability_targets(table: pd.DataFrame, availability_targets: list[float]) -> pd.DataFrame:
    """Model 1's function of the same name on the shopping list's
    `availability` column, with the output's `stock_level` column renamed
    to `step`. Since the list buys by availability per dollar, the step it
    finds for a target is the cheapest of the list's steps reaching it."""
    baskets = _basket_for_availability_targets(table, availability_targets)
    return baskets.rename(columns={"stock_level": "step"})


def table_rows(params: AircraftAvailabilityInput, *, raised_precision: bool = False) -> int:
    """The most rows `analytic_shopping_list` can have, known without
    computing it: step 0 and one row per step, at most one step per unit
    above the stock every item starts from and at most Model 2's
    `allocation_steps` under the cost cap (a step buys one unit or more)."""
    params = _from_start(params, pipeline_start(params))
    levels = [item.max_stock_level - item.existing_quantity for item in params.items]
    steps = allocation_steps(
        [item.unit_price for item in params.items], [as_work(level) for level in levels], params.cost_cap
    )
    return min(sum(levels), math.floor(steps)) + 1 if math.isfinite(steps) else sum(levels) + 1


# The work, in the unit of Model 1's `work`, of each stock level of an item
# from its existing quantity (its ln q and hull), of each product variant it is installed
# on at that level (equation (2.4)), of a step of the list and of each item's
# stock written in it; `Decimal` levels and terms cost DECIMAL_TIMES as much
LEVEL_WORK = 3.0
APPLICATION_WORK = 0.5
DECIMAL_TIMES = 30.0
STEP_WORK = 15.0
STOCK_WORK = 1.0
# and of a run however small, and of each item's Model 1 postcheck (pandas'
# fixed cost, about 1.7 ms measured, whatever the table's size)
RUN_WORK = 1000.0
ITEM_CHECK_WORK = 1000.0
# and of each application, whatever the stock levels: its use factor, its installed units and its
# slots, in precompute, the core and postcheck (about 17 to 42 microseconds an application measured,
# the most for items with hourly demand on a share of their product variants, and about 16 more for
# postcheck's check of the slots)
APPLICATION_RUN_WORK = 30.0
# per product variant, each call's passes over the product variants (sizes, fleet, use factors),
# whether or not an item is on it
PRODUCT_VARIANT_WORK = 3.0
# and, at raised precision, of each product variant at each level: equation (2.4) in
# logarithms, a Decimal ln(1 - x), and on several product variants or a share an
# exponential and a logarithm more (about 10 to 280 microseconds a term
# measured, the most for half the slots empty on a share of the aircraft)
DECIMAL_LOG_WORK = 100.0


def work(params: AircraftAvailabilityInput, *, raised_precision: bool = False) -> float:
    """An upper bound, up to the constants measured for it, on the
    elementary steps `analytic_shopping_list(params,
    raised_precision=raised_precision)` takes, known without running it:
    Model 1's `tables_work` for the items' tables (one per distinct
    pipeline), its levels from the existing
    quantity with their applications, and the steps of the list. It also
    counts the item tables `precompute` (up to the existing quantity) and
    `postcheck` (up to `max_stock_level` at most, and for an item it never
    bought, up to its existing quantity and its `max_stock_level`) compute
    again, each item's Model 1 postcheck, each application's use factor,
    slots and postcheck, and the passes over the product variants, so that it bounds
    the three together. At the precision the run uses
    (`runs_in_decimal`), and from the stock the list starts from."""
    params = _from_start(params, pipeline_start(params))
    applications: dict[str, int] = defaultdict(int)
    for a in params.applications:
        applications[a.item_name] += 1
    raised_precision = runs_in_decimal(params, raised_precision=raised_precision)
    times = DECIMAL_TIMES if raised_precision else 1.0
    tables = 2 * tables_work([_as_model_1(item) for item in params.items], raised_precision=raised_precision)
    tables += 2 * tables_work(
        [_as_model_1(item, item.existing_quantity) for item in params.items], raised_precision=raised_precision
    )
    levels = terms = 0.0
    for item in params.items:
        stock_levels = as_work(item.max_stock_level - item.existing_quantity + 1)
        levels += stock_levels * (LEVEL_WORK + APPLICATION_WORK * applications[item.item_name])
        if applications[item.item_name]:
            terms += stock_levels * applications[item.item_name]
    steps = allocation_steps(
        [item.unit_price for item in params.items],
        [as_work(item.max_stock_level - item.existing_quantity) for item in params.items],
        params.cost_cap,
    )
    checks = (
        ITEM_CHECK_WORK * len(params.items)
        + APPLICATION_RUN_WORK * len(params.applications)
        + PRODUCT_VARIANT_WORK * len(params.product_variants)
    )
    logarithms = DECIMAL_LOG_WORK * terms if raised_precision else 0.0
    return finite_or_inf(
        RUN_WORK
        + checks
        + tables
        + times * levels
        + logarithms
        + steps * (STEP_WORK + STOCK_WORK * len(params.items))
    )


def precompute(raw: object, params: AircraftAvailabilityInput, *, raised_precision: bool = False) -> list[Check]:
    """How this input's result will be computed, as a record: the items' input
    paths, every item's Model 1 decision, the start at the pipelines' means
    (`start_checks`), the use factors and the arithmetic of the list; a warning
    for an item with no availability at the stock it starts from or no stock to
    buy, and for use factors beyond the range of doubles or a
    quantity_per_system or installed units beyond the largest double, for which
    the run is computed at raised precision. `ValueError` if an item cannot be
    tabulated (Model 1's range) or equation (2.4) is not a probability at the
    stock it starts from (`check_slots`)."""
    # the raw input's paths are recorded first; a caller holding only the final input has none
    paths = raw.path_checks() if hasattr(raw, "path_checks") else []
    in_decimal, installed, factors, exact = _arithmetic(params, raised_precision)
    automatic = in_decimal and not raised_precision
    items = [
        check
        for item in params.items
        for check in _item_precompute(None, _as_model_1(item), raised_precision=in_decimal, decimal_values=in_decimal)
    ]
    beyond = beyond_doubles(exact)
    large = beyond_largest_double(params)
    causes = [
        *(["a use factor is beyond the range of doubles"] if beyond else []),
        *(
            ["a fleet, a quantity_per_system or an item's installed units are beyond the largest double"]
            if large
            else []
        ),
    ]
    if automatic:
        # Model 1 records raised precision as requested; here the input asked for it
        reason = f"Raised precision is used: {' and '.join(causes)}."
        items = [
            replace(check, finding=reason) if check.finding == "Raised precision was requested." else check
            for check in items
        ]
    start = pipeline_start(params)
    params = _from_start(params, start)
    starts_at = "the stock it starts from" if start.on else "its existing quantity"
    backorders = starting_backorders(params, raised_precision=in_decimal)
    check_slots(params, backorders, installed=installed, factors=factors)
    starting = log_item_availability(params, backorders, in_decimal=in_decimal, installed=installed, factors=factors)
    edges = [
        Check(
            "precompute",
            item.item_name,
            f"{item.item_name} has no availability at {starts_at} (in the run's arithmetic, where a share of "
            "slots empty close to 1 can round to 1): every aircraft carrying it is expected to "
            "miss a unit, so the aircraft availability is 0 "
            + ("until it is bought." if item.max_stock_level > item.existing_quantity else "on every row of the list."),
            "Its first units that give it an availability above 0 have an infinite sort value and are bought "
            "first, whatever they cost, unless cost_cap ends the list first; the list starts from an availability "
            "of 0 (postcheck says if no stock level up to max_stock_level gives it one)."
            if item.max_stock_level > item.existing_quantity
            else "None of it can be bought; its own warning says so.",
            "warning",
        )
        for item in params.items
        if starting.get(item.item_name) == -math.inf
    ]
    edges += [
        Check(
            "precompute",
            item.item_name,
            f"{item.item_name} has no stock to buy: its max_stock_level is "
            f"{starts_at if start.on else 'its existing_quantity'}, {item.existing_quantity}.",
            f"Its component availability stays at {starts_at if start.on else 'its existing quantity'}'s in every step. "
            "Raise max_stock_level to let the list buy it.",
            "warning",
        )
        for item in params.items
        if item.max_stock_level == item.existing_quantity
    ]
    if beyond:
        edges.append(
            Check(
                "precompute",
                "all items",
                "These use factors are beyond the range of doubles (they would round to 0, a subnormal or "
                "infinity): "
                + "; ".join(
                    f"{name} on {product_variant}: {_text(value)}" for (name, product_variant), value in beyond.items()
                )
                + ".",
                f"The whole run is computed at raised precision ({DECIMAL_DIGITS} digits)"
                + (", as requested." if raised_precision else ", as if it had been requested."),
                "warning" if automatic else "info",
            )
        )
    if large:
        edges.append(
            Check(
                "precompute",
                "all items",
                "These are beyond the largest double (they would overflow): " + "; ".join(large) + ".",
                f"The whole run is computed at raised precision ({DECIMAL_DIGITS} digits)"
                + (", as requested." if raised_precision else ", as if it had been requested."),
                "warning" if automatic else "info",
            )
        )
    by_hour = [item.item_name for item in params.items if item.demand_per_operating_hour]
    if not by_hour:
        use = Check(
            "precompute",
            "all items",
            "No item's demand rate was given per operating hour.",
            "Every use factor is 1: an item's backorders fall on its installed units in proportion to their number "
            "(equation 2.1).",
            "info",
        )
    else:
        hourly = [value for (name, _), value in exact.items() if name in by_hour]
        use = Check(
            "precompute",
            "all items",
            f"The demand rates of {', '.join(by_hour)} are treated as per operating hour: a complete input path gives "
            "them so.",
            "Their backorders fall on their installed units in proportion to the hours they operate (use factors, "
            f"equation 2.3), from {_text(min(hourly))} to {_text(max(hourly))}; every other item's use factor is 1 "
            "(equation 2.1).",
            "info",
        )
    if in_decimal:
        arithmetic = Check(
            "precompute",
            "all items",
            "Raised precision was requested." if raised_precision else f"Raised precision is used: {' and '.join(causes)}.",
            f"The component availabilities, their logarithms, the sort values and the totals are computed in "
            f"{DECIMAL_DIGITS}-digit arithmetic from the item tables' unrounded values.",
            "info",
        )
    else:
        arithmetic = Check(
            "precompute",
            "all items",
            "No raised precision was requested.",
            "The component availabilities, sort values and totals are computed in double precision.",
            "info",
        )
    return [*paths, *items, *start_checks(start), *edges, use, arithmetic]


def _never_available(
    params: AircraftAvailabilityInput,
    tables: dict[str, pd.DataFrame],
    installed: dict[str, Any],
    factors: dict[tuple[str, str], Any],
    in_decimal: bool,
) -> list[Check]:
    """A warning per item the list never buys, though it has stock to buy,
    whose availability is 0 at its max_stock_level, so at every stock
    level up to it."""
    unbought = [
        item
        for item in params.items
        if tables[item.item_name].index[-1] == item.existing_quantity < item.max_stock_level
    ]
    log_tops = log_item_availability(
        params,
        {
            item.item_name: backorder_table(_as_model_1(item), raised_precision=in_decimal, decimal_values=in_decimal)
            .loc[item.max_stock_level, "expected_backorders"]
            for item in unbought
        },
        in_decimal=in_decimal,
        installed=installed,
        factors=factors,
    )
    return [
        Check(
            "postcheck",
            item.item_name,
            f"{item.item_name} has no availability at any stock level up to its max_stock_level, "
            f"{item.max_stock_level}: the aircraft availability is 0 on every row.",
            "Its share of slots empty (use factor times expected backorders over installed units) rounds to 1 on "
            f"every product variant even in {DECIMAL_DIGITS}-digit arithmetic."
            if in_decimal
            else "Its share of slots empty (use factor times expected backorders over installed units) rounds to 1 on "
            "every product variant in doubles, from its backorders or the input's numbers. Computing this model at "
            f"raised precision ({DECIMAL_DIGITS} digits) resolves them, or refuses the input where exact arithmetic "
            "finds more backorders than slots.",
            "warning",
            not in_decimal,
        )
        for item in unbought
        if log_tops[item.item_name] == -math.inf
    ]


def _levels(count: int) -> str:
    return "1 stock level" if count == 1 else f"{count} stock levels"


def _underflowing_slots(
    params: AircraftAvailabilityInput,
    tables: dict[str, pd.DataFrame],
    installed: dict[str, float],
    factors: dict[tuple[str, str], float],
) -> list[Check]:
    """A warning per application whose share of slots empty is below the
    smallest normal double at a stock level the list reaches, where its
    backorders are not 0: its gains there lose digits or round to 0."""
    checks = []
    backorders = {name: table["expected_backorders"].to_numpy(dtype=float) for name, table in tables.items()}
    for a in params.applications:
        ebo = backorders[a.item_name]
        with np.errstate(under="ignore"):
            x = factors[a.item_name, a.product_variant_name] * ebo / installed[a.item_name]
        low = (ebo != 0) & (np.abs(x) < sys.float_info.min)
        if low.any():
            checks.append(
                Check(
                    "postcheck",
                    a.item_name,
                    f"On {a.product_variant_name}, {a.item_name}'s share of slots empty (use factor "
                    f"{_text(factors[a.item_name, a.product_variant_name])} times its expected backorders over "
                    f"{_text(installed[a.item_name])} installed units) is below the smallest normal double at "
                    f"{_levels(int(low.sum()))}, from {int(tables[a.item_name].index[low.argmax()])}.",
                    "Its gains there lose digits or round to 0 in doubles. Computing this model at raised precision "
                    f"({DECIMAL_DIGITS} digits) holds them.",
                    "warning",
                    True,
                )
            )
    return checks


def postcheck(params: AircraftAvailabilityInput, table: pd.DataFrame, *, raised_precision: bool = False) -> list[Check]:
    """What the computed list shows that its reader has to know: an
    availability outside [0, 1] or falling, a negative sort value or
    backorders, with what would remove them, in the list and in each
    item's Model 1 table up to the highest stock level the list reaches
    (Model 1's `postcheck`, its warnings only; the table is computed
    again); and, as a record, the steps that buy a group of units. In the
    arithmetic the run used (`runs_in_decimal`)."""
    start = pipeline_start(params)
    params = _from_start(params, start)
    raised_precision, installed, factors, _ = _arithmetic(params, raised_precision)
    reached = [_as_model_1(item, int(table[f"stock_level_{item.item_name}"].max())) for item in params.items]
    tables = dict(
        zip(
            (item.item_name for item in reached),
            backorder_tables(reached, raised_precision=raised_precision),
            strict=True,
        )
    )
    items = [
        check
        for item in reached
        for check in _item_postcheck(
            # an item started at its pipeline's mean is not told to lower its max_stock_level
            item.model_copy(update={"start_at_pipeline_mean": item.item_name in start.on}),
            tables[item.item_name],
            raised_precision=raised_precision,
        )
        if check.level != "info"
    ]
    items += _never_available(params, tables, installed, factors, raised_precision)
    if not raised_precision:
        items += _underflowing_slots(params, tables, installed, factors)
    findings = out_of_range(
        table, {"availability": (0.0, 1.0), "expected_backorders": (0.0, None), "sort_value": (0.0, None)}
    )
    falls = table["availability"].diff() < 0
    flat = (table["sort_value"] == 0) & (table["units_purchased"] > 0)
    if flat.any():
        findings.append(
            f"the sort value is exactly 0 at {int(flat.sum())} of {len(table) - 1} steps, the first at step "
            f"{flat.idxmax()}: the step's gain in availability rounds to 0 as a double."
        )
    if falls.any():
        findings.append(
            f"availability falls at {int(falls.sum())} of {len(table) - 1} steps, the first at step {falls.idxmax()}: "
            "a step with a negative sort value was taken."
        )
    if not findings:
        checks = [] if items else [Check("postcheck", "all items", "Every value is within its valid range.", "", "info")]
    elif raised_precision:
        decision = (
            f"These steps lie below what the item tables resolve even in {DECIMAL_DIGITS}-digit arithmetic, or "
            "below what the table's doubles hold; read them as no change"
            f"{'' if start.on else ', or lower cost_cap or max_stock_level'}."
        )
        checks = [Check("postcheck", "all items", finding, decision, "warning") for finding in findings]
    else:
        decision = (
            "This is rounding residue of double-precision arithmetic in the items' backorders and component "
            "availabilities, which the source's sort values are formed from. Computing this model at raised "
            f"precision ({DECIMAL_DIGITS} digits) resolves most of it up to the items' default max_stock_level; "
            "its postcheck reports what remains."
        )
        checks = [Check("postcheck", "all items", finding, decision, "warning", True) for finding in findings]
    checks = items + checks
    grouped = table[table["units_purchased"] > 1]
    if not grouped.empty:
        names = ", ".join(dict.fromkeys(grouped["item_purchased"]))
        checks.append(
            Check(
                "postcheck",
                "all items",
                f"{len(grouped)} {'steps buy' if len(grouped) > 1 else 'step buys'} several units of one item at "
                f"once ({names}): there the improvement in availability from a unit is greater than from the unit "
                "before it.",
                "As the source does (Appendix C), those units are one group with their geometric mean improvement "
                "factor; the stock levels inside a group are not on the curve.",
                "info",
            )
        )
    return checks
