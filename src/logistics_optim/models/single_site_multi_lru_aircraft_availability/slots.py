"""Model 8: where each item's stock starts, the installed units (the slots), the use factors, and an item's availability
on a product variant.

Equation numbers are O'Malley's, The Aircraft Availability Model (1983).
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from decimal import Decimal, localcontext
from typing import Any

import numpy as np

from ...availability import decimal_expm1, decimal_log1p, log_component_availability
from ...pipeline_start import ItemStart, PipelineStart, no_start, starting_stocks
from ...precision import decimal_context
from ..single_site_single_lru.compute import backorder_table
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
