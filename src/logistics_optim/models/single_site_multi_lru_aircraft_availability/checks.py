"""Model 8: the checks made before the shopping list is computed, and those of the list.

Equation numbers are O'Malley's, The Aircraft Availability Model (1983).
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

from ...checks import Check, out_of_range
from ...pipeline_start import start_checks
from ...precision import DECIMAL_DIGITS
from ..single_site_single_lru.compute import backorder_table, backorder_tables
from ..single_site_single_lru.compute import postcheck as _item_postcheck
from ..single_site_single_lru.compute import precompute as _item_precompute
from .schema import AircraftAvailabilityInput
from .slots import (
    _arithmetic,
    _as_model_1,
    _from_start,
    _text,
    beyond_doubles,
    beyond_largest_double,
    check_slots,
    log_item_availability,
    pipeline_start,
    starting_backorders,
)

# what Model 1 records of raised precision
REQUESTED = "Raised precision was requested."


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
    beyond, large = beyond_doubles(exact), beyond_largest_double(params)
    causes = [
        *(["a use factor is beyond the range of doubles"] if beyond else []),
        *(
            ["a fleet, a quantity_per_system or an item's installed units are beyond the largest double"]
            if large
            else []
        ),
    ]
    reason = REQUESTED if raised_precision else f"Raised precision is used: {' and '.join(causes)}."
    items = [
        # Model 1 records raised precision as requested, also where the input asked for it
        replace(check, finding=reason) if check.finding == REQUESTED else check
        for item in params.items
        for check in _item_precompute(None, _as_model_1(item), raised_precision=in_decimal, decimal_values=in_decimal)
    ]
    start = pipeline_start(params)
    params = _from_start(params, start)
    backorders = starting_backorders(params, raised_precision=in_decimal)
    check_slots(params, backorders, installed=installed, factors=factors)
    log_starting = log_item_availability(
        params, backorders, in_decimal=in_decimal, installed=installed, factors=factors
    )
    return [
        *paths,
        *items,
        *start_checks(start),
        *_starting_stock_checks(params, log_starting, started=bool(start.on)),
        *_beyond_double_checks(beyond, large, raised_precision=raised_precision),
        _use_factor_check(params, exact),
        _arithmetic_check(reason if in_decimal else None),
    ]


def _starting_stock_checks(
    params: AircraftAvailabilityInput, log_starting: dict[str, Any], *, started: bool
) -> list[Check]:
    """A `warning` per item with no availability at the stock it starts from
    (`log_starting`, the logarithms there), then one per item with no stock to
    buy. `params` is the input from the start on; `started`, whether some
    item starts at its pipeline's mean."""
    starts_at = "the stock it starts from" if started else "its existing quantity"
    unavailable = [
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
        if log_starting.get(item.item_name) == -math.inf
    ]
    return unavailable + [
        Check(
            "precompute",
            item.item_name,
            f"{item.item_name} has no stock to buy: its max_stock_level is "
            f"{starts_at if started else 'its existing_quantity'}, {item.existing_quantity}.",
            f"Its component availability stays at {starts_at}'s in every step. "
            "Raise max_stock_level to let the list buy it.",
            "warning",
        )
        for item in params.items
        if item.max_stock_level == item.existing_quantity
    ]


def _beyond_double_checks(
    beyond: dict[tuple[str, str], Decimal], large: list[str], *, raised_precision: bool
) -> list[Check]:
    """The use factors (`beyond_doubles`) and the numbers of units (`beyond_largest_double`) for which the run is
    computed at raised precision: a `warning` each, or an `info` check where that was asked for."""
    findings = []
    if beyond:
        findings.append(
            "These use factors are beyond the range of doubles (they would round to 0, a subnormal or "
            "infinity): "
            + "; ".join(
                f"{name} on {product_variant}: {_text(value)}" for (name, product_variant), value in beyond.items()
            )
            + "."
        )
    if large:
        findings.append("These are beyond the largest double (they would overflow): " + "; ".join(large) + ".")
    decision = f"The whole run is computed at raised precision ({DECIMAL_DIGITS} digits)" + (
        ", as requested." if raised_precision else ", as if it had been requested."
    )
    level = "info" if raised_precision else "warning"
    return [Check("precompute", "all items", finding, decision, level) for finding in findings]


def _use_factor_check(params: AircraftAvailabilityInput, exact: dict[tuple[str, str], Decimal]) -> Check:
    """Which items' backorders follow operating hours, and between which use factors (`exact`)."""
    by_hour = [item.item_name for item in params.items if item.demand_per_operating_hour]
    if not by_hour:
        return Check(
            "precompute",
            "all items",
            "No item's demand rate was given per operating hour.",
            "Every use factor is 1: an item's backorders fall on its installed units in proportion to their number "
            "(equation 2.1).",
            "info",
        )
    hourly = [value for (name, _), value in exact.items() if name in by_hour]
    return Check(
        "precompute",
        "all items",
        f"The demand rates of {', '.join(by_hour)} are treated as per operating hour: a complete input path gives "
        "them so.",
        "Their backorders fall on their installed units in proportion to the hours they operate (use factors, "
        f"equation 2.3), from {_text(min(hourly))} to {_text(max(hourly))}; every other item's use factor is 1 "
        "(equation 2.1).",
        "info",
    )


def _arithmetic_check(raised_because: str | None) -> Check:
    """The arithmetic of the list: raised precision with its reason, or double precision without one."""
    if raised_because is None:
        return Check(
            "precompute",
            "all items",
            "No raised precision was requested.",
            "The component availabilities, sort values and totals are computed in double precision.",
            "info",
        )
    return Check(
        "precompute",
        "all items",
        raised_because,
        f"The component availabilities, their logarithms, the sort values and the totals are computed in "
        f"{DECIMAL_DIGITS}-digit arithmetic from the item tables' unrounded values.",
        "info",
    )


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
