"""Model 9: the checks made before the shopping list is computed, and those of the list.

Reference: Slay et al. (1996).
"""

from __future__ import annotations

from decimal import localcontext

import numpy as np
import pandas as pd

from ...availability import in_range_check
from ...checks import Check, out_of_range
from ...pipeline_start import start_checks
from ...precision import DECIMAL_DIGITS, decimal_context
from ..depot_multi_site_single_lru.compute import variance_below_mean
from .pipelines import (
    Params,
    ProgramHours,
    _total,
    item_pipeline_means,
    pipeline_means,
    pipeline_start,
)
from .schema import LRUItem, depot_stock_column
from .tables import _depot_table, _site_moments


def precompute(raw: object, params: Params, *, raised_precision: bool = False) -> list[Check]:
    """How this input's table will be computed, as a record: each item's
    removal-rate path, its pipelines on the evaluation day and the
    arithmetic, then the start at the pipelines' means (`start_checks`) and
    the approximation. `ValueError` if it cannot be
    computed at all (`check_computable`)."""
    means = item_pipeline_means(params, raised_precision=raised_precision)
    paths = [check for item in getattr(raw, "items", []) for check in item.path_checks()]
    return [
        *paths,
        *(
            check
            for item in params.items
            for check in _item_checks(params, item, means[item.item_name], raised_precision=raised_precision)
        ),
        *start_checks(pipeline_start(params)),
        _approximation_check(params),
    ]


def _item_checks(params: Params, item: LRUItem, means: dict[str, float], *, raised_precision: bool) -> list[Check]:
    day = params.evaluation_day
    pipelines = Check(
        "precompute",
        item.item_name,
        f"At the end of day {day} the item has on average {means['site_repair']:g} units in site repair, "
        f"{means['order_and_shipping']:g} in order and shipping, and {means['depot_repair']:g} in depot repair on day "
        f"{day - item.order_and_shipping_time}, from the operating hours of the days each pipeline reaches back to.",
        "These are the means (and variances) its site and depot tables are computed from.",
        "info",
    )
    mean = _total(means)
    if raised_precision:
        precision = Check(
            "precompute",
            item.item_name,
            "Raised precision was requested.",
            f"Its tables are computed in {DECIMAL_DIGITS}-digit decimal arithmetic. The shopping list keeps the "
            "logarithms of its confidences in decimal up to each exp, and rounds its expected backorders to doubles.",
            "info",
        )
    else:
        precision = Check(
            "precompute",
            item.item_name,
            f"The mean number of units in its pipeline with no stock at the depot is {mean:g}. Every stock level's "
            "backorder probability and expected backorders are computed from their definitions, which double "
            "precision resolves at any mean.",
            "Its tables are computed in double precision.",
            "info",
        )
    return [pipelines, precision]


def _approximation_check(params: Params) -> Check:
    if params.approximation == "metric":
        decision = "Every item's site pipeline is taken as Poisson (a constant variance-to-mean ratio of 1)."
    else:
        decision = (
            "An item's site pipeline is taken as negative binomial with its mean and variance when the depot "
            "holds stock, and as Poisson when it holds none (VARI-METRIC)."
        )
    return Check("precompute", "all items", f"The approximation is {params.approximation}.", decision, "info")


# a fall of availability at a step by at most this much is rounding, not the shopping list's choice
ROUNDING_FALL = 1e-12

# At raised precision, the error taken for a change in a log confidence next to 0, in units of the last of
# DECIMAL_DIGITS digits per cube of the rows the item's table runs over. Chosen from measurements, not a bound:
# against 160 digits the largest error found was 6.2, over some 480 random items with pipeline means of 2 to 250,
# maximum stocks of 60 to 560, depot repair shares of 0.001 to 1 and 1 to 3 systems.
CHANGE_ERROR = 10.0


def _unresolved_steps(params: Params, table: pd.DataFrame) -> pd.Series:
    """Per step, whether the best benefit per unit price is positive but, at
    raised precision, at most the limit on a benefit (from `CHANGE_ERROR`)
    over the unit price of the cheapest item that can still be bought: such
    an item's unresolved benefit can outrank a dear one's resolved benefit.
    The limit is chosen from measurements, so a step decided by rounding can
    be missed."""
    systems = params.number_of_systems
    size = max(item.max_stock_level + systems * item.quantity_per_system for item in params.items)
    # a benefit sums the changes over D = 0..NAC with weights of at most 1
    resolution = CHANGE_ERROR * float(size) ** 3 * 10.0**-DECIMAL_DIGITS * (systems + 1)
    stock = table[[f"stock_level_{item.item_name}" for item in params.items]].to_numpy()[:-1]
    buyable = stock < np.array([item.max_stock_level for item in params.items])
    least_price = np.where(buyable, [item.unit_price for item in params.items], np.inf).min(axis=1)
    scaled = table["scaled_marginal_value"].iloc[1:].astype(float)
    with np.errstate(over="ignore"):
        return (scaled > 0) & (scaled * least_price <= resolution)


def postcheck(params: Params, table: pd.DataFrame, *, raised_precision: bool = False) -> list[Check]:
    """What the computed table shows that its reader has to know:
    expected backorders below zero or going up, availability above 1 or
    falling by at most `ROUNDING_FALL` at a step (rounding residue), a
    depot backorder variance below its mean where the site's pipeline fell
    back to the Poisson (`_depot_variance_checks`), availability below 0
    (the source's count of more than NAC systems down), availability falling by more at a step (the shopping list's
    choice), steps where no item's benefit is positive (a warning, or an
    info check where availability is already within `ROUNDING_FALL` of
    1), at raised precision steps whose best benefit is positive but too
    small for its arithmetic to rank the items by (a warning or an info
    check, likewise), steps whose best benefit per unit price is beyond the
    largest double (a warning), and steps whose `marginal_value` is too
    small for a double."""
    change = table["availability"].diff()
    # per step: the best benefit per unit price, and whether availability was full before it, as far as doubles tell
    scaled = table["scaled_marginal_value"].iloc[1:]
    full = 1 - table["availability"].shift(1).iloc[1:] <= ROUNDING_FALL
    checks = [
        *_rounding_checks(params, table, change, raised_precision=raised_precision),
        *_depot_variance_checks(params, table, raised_precision=raised_precision),
        *_fall_checks(change),
        *_no_benefit_checks(scaled <= 0, full, raised_precision=raised_precision),
        *(_unresolved_checks(_unresolved_steps(params, table), full) if raised_precision else []),
        *_beyond_double_checks(scaled),
        *_below_zero_checks(params, table),
    ]
    if not [check for check in checks if check.level == "warning" and not _is_below_zero(check)]:
        checks.insert(0, in_range_check(table, "all items"))
    return checks + _underflow_checks(table, scaled)


def _rounding_checks(
    params: Params, table: pd.DataFrame, change: pd.Series, *, raised_precision: bool
) -> list[Check]:
    """A `warning` per finding that is rounding residue: a value outside its
    range, expected backorders going up, and availability falling by at most
    `ROUNDING_FALL` (`change`, its difference at each step)."""
    findings = out_of_range(table, {"expected_backorders": (0.0, None), "availability": (None, 1.0)})
    rises = table["expected_backorders"].astype(float).diff() > 0
    if rises.any():
        findings.append(
            f"expected_backorders goes up at {int(rises.sum())} of {len(table) - 1} steps, the first at step "
            f"{rises.idxmax()}."
        )
    rounding = (change < 0) & (change >= -ROUNDING_FALL)
    if rounding.any():
        findings.append(
            f"availability goes down by at most {ROUNDING_FALL:g} at {int(rounding.sum())} of {len(table) - 1} "
            f"steps, the first at step {rounding.idxmax()}."
        )
    if not findings:
        return []
    if raised_precision:
        decision = (
            f"These steps lie below what the item tables' recursions resolve even in {DECIMAL_DIGITS}-digit "
            "arithmetic, or below a double's resolution of availability near 1. Computed without raised "
            "precision, the tables' rows are summed from their definitions, which resolve them; or read them as "
            "no backorders and full availability"
            f"{'' if pipeline_start(params).on else ', or lower cost_cap'}."
        )
    else:
        decision = (
            "This is rounding residue of double-precision arithmetic where the true value is close to its "
            f"bound. Computing this model at raised precision ({DECIMAL_DIGITS} digits) removes it."
        )
    return [
        Check("postcheck", "all items", finding, decision, "warning", not raised_precision) for finding in findings
    ]


def _fall_checks(change: pd.Series) -> list[Check]:
    """A `warning` where availability falls at a step by more than rounding: the shopping list's choice."""
    falls = change < -ROUNDING_FALL
    if not falls.any():
        return []
    return [
        Check(
            "postcheck",
            "all items",
            f"availability goes down by more than {ROUNDING_FALL:g} at {int(falls.sum())} of "
            f"{len(change) - 1} steps, the first at step {falls.idxmax()}.",
            "The shopping list ranks spares by the source's first-order estimate of their benefit (4-19), "
            "and splits each item's spares to minimize its expected backorders, not its systems down; a "
            "row before such a step reaches its availability for less.",
            "warning",
        )
    ]


def _no_benefit_checks(flat: pd.Series, full: pd.Series, *, raised_precision: bool) -> list[Check]:
    """The steps where no item's benefit is positive (`flat`): a `warning`
    where availability is below 1, an `info` check where it is `full`."""
    checks = []
    if (flat & ~full).any():
        decision = (
            "The source's benefit (4-19) finds no spare there that raises availability: the items left change no "
            "confidence that counts (theirs are already 1 in this arithmetic while items at their "
            "max_stock_level hold the systems down), the split of their next spare lowers one of their "
            "confidences, or the probability of at most number_of_systems systems down is 0 in this arithmetic. "
            "The list still buys a spare, of the first item listed among those ranked highest, so the rows "
            "after such a step can reach a target for more than it needs; a higher max_stock_level for the "
            "items holding availability down lets the list buy them."
        )
        if not raised_precision:
            decision += (
                f" Raised precision ({DECIMAL_DIGITS} digits) resolves confidences closer to 1 and to 0, which "
                "can tell the spares apart."
            )
        checks.append(
            Check(
                "postcheck",
                "all items",
                f"No item's benefit per unit price is positive at {int((flat & ~full).sum())} of {len(flat)} "
                f"steps where availability is below 1, the first at step {(flat & ~full).idxmax()}.",
                decision,
                "warning",
                not raised_precision,
            )
        )
    if (flat & full).any():
        checks.append(
            Check(
                "postcheck",
                "all items",
                f"No item's benefit per unit price is positive at {int((flat & full).sum())} of {len(flat)} "
                f"steps where availability is already within {ROUNDING_FALL:g} of 1, the first at step "
                f"{(flat & full).idxmax()}.",
                "No spare raises availability there by what this arithmetic resolves; which item the list buys "
                "at those steps is arbitrary.",
                "info",
            )
        )
    return checks


def _unresolved_checks(unresolved: pd.Series, full: pd.Series) -> list[Check]:
    """The steps whose best benefit is too small for raised precision to
    rank the items by (`_unresolved_steps`): a `warning` where availability
    is below 1, an `info` check where it is `full`."""
    checks = []
    for steps, where, level in (
        (unresolved & ~full, "availability is below 1", "warning"),
        (unresolved & full, f"availability is already within {ROUNDING_FALL:g} of 1", "info"),
    ):
        if not steps.any():
            continue
        consequence = (
            ", so the rows after such a step can reach a target for more than it needs" if level == "warning" else ""
        )
        checks.append(
            Check(
                "postcheck",
                "all items",
                f"The best benefit per unit price is positive but too small for {DECIMAL_DIGITS}-digit arithmetic "
                f"to rank the items by at {int(steps.sum())} of {len(steps)} steps where {where}, the first "
                f"at step {steps.idxmax()}.",
                "Where more than one item is still below its max_stock_level, rounding in the items' confidences "
                f"can decide which one the list buys{consequence}. Computed without raised precision, the "
                "confidences are summed from their definitions, which resolves benefits down to the range of a "
                "double.",
                level,
            )
        )
    return checks


def _beyond_double_checks(scaled: pd.Series) -> list[Check]:
    """A `warning` where the best benefit per unit price (`scaled`) is beyond the largest double."""
    overflow = np.isposinf(scaled.astype(float))
    if not overflow.any():
        return []
    return [
        Check(
            "postcheck",
            "all items",
            f"The best benefit per unit price is beyond the largest double at {int(overflow.sum())} of "
            f"{len(scaled)} steps, the first at step {overflow.idxmax()}: a unit price is that much smaller "
            "than the benefit of its spare.",
            "Those items' ratios are all infinite there, so the list buys the first of them listed, whichever "
            "is best. Give unit_price and cost_cap in a larger unit (thousands, say): every ratio is divided "
            "by the same factor, so the ranking is the source's and the ratios are representable.",
            "warning",
        )
    ]


def _underflow_checks(table: pd.DataFrame, scaled: pd.Series) -> list[Check]:
    """An `info` check where `marginal_value` is 0 and the benefit it was formed from (`scaled`) is not."""
    underflow = (table["marginal_value"].iloc[1:] == 0) & (scaled != 0)
    if not underflow.any():
        return []
    return [
        Check(
            "postcheck",
            "all items",
            f"marginal_value is smaller in magnitude than the smallest positive double at {int(underflow.sum())} "
            f"of {len(scaled)} steps, the first at step {underflow.idxmax()}, and is stored as 0 there.",
            "The list ranks the items by scaled_marginal_value, the same benefit with every weight divided by "
            "the step's probability of at most number_of_systems systems down: the order is the same, and "
            "it stays representable.",
            "info",
        )
    ]


def _depot_variance_checks(params: Params, table: pd.DataFrame, *, raised_precision: bool) -> list[Check]:
    """Under `vari-metric`, a `warning` per item with rows of the shopping
    list where the item's split holds depot stock and the site's mean is
    positive, but the depot's backorder variance is below its mean by more
    than rounding (Model 3's `variance_below_mean`) or below zero, which
    the source rules out: the site's pipeline was taken as Poisson there
    (`_site_excess`). Where the two are equal up to rounding, the Poisson
    is the negative binomial to the arithmetic's resolution, and nothing is
    recorded."""
    if params.approximation == "metric":
        return []
    if raised_precision:
        decision = (
            f"At those depot stocks the depot's backorders lie below what its table's recursions resolve in "
            f"{DECIMAL_DIGITS}-digit arithmetic, and the item's site backorders and confidences there are "
            "the Poisson's, not the source's negative binomial's. Computed without raised precision, the depot's "
            "table is summed from its definitions, which resolve them."
        )
    else:
        decision = (
            "At those depot stocks the item's site backorders and confidences are the Poisson's, not the "
            "source's negative binomial's. Raised precision would not remove it: its recursions resolve the "
            "depot's table less well than doubles at deep depot stock."
        )
    hours = ProgramHours(params.operating_program)
    checks = []
    with localcontext(decimal_context()):
        for item in params.items:
            means = pipeline_means(item, hours, params.evaluation_day)
            depot = _depot_table(item, means, raised_precision)
            positive = [_site_moments(means, ebo, ebo)[0] > 0 for ebo in depot["expected_backorders"]]
            ebo = depot["expected_backorders"].astype(float)
            vbo = depot["backorder_variance"].astype(float)
            below = (variance_below_mean(vbo, ebo) | (vbo < 0)).to_numpy()
            found = (depot.index.to_numpy() > 0) & np.array(positive) & below
            under = pd.Series(found[table[depot_stock_column(item.item_name)].to_numpy()], index=table.index)
            if under.any():
                checks.append(
                    Check(
                        "postcheck",
                        item.item_name,
                        f"The depot's backorder variance of {item.item_name} is below its expected backorders by "
                        f"more than rounding, or below zero, in {int(under.sum())} of {len(table)} rows where the "
                        f"item's split holds depot stock, the first at step {under.idxmax()}, although the "
                        "source's analysis has it above; the site's pipeline was taken as Poisson there, the "
                        "limit of the negative binomial as its variance approaches its mean.",
                        decision,
                        "warning",
                    )
                )
    return checks


def _is_below_zero(check: Check) -> bool:
    return check.finding.startswith("availability is below 0")


def _below_zero_checks(params: Params, table: pd.DataFrame) -> list[Check]:
    below = table["availability"] < 0
    if not below.any():
        return []
    return [
        Check(
            "postcheck",
            "all items",
            f"availability is below 0 in {int(below.sum())} of {len(table)} rows, the first at step "
            f"{below.idxmax()}: there the items' backorders are likely to hold down more than all "
            f"{params.number_of_systems} systems.",
            "The source's expected number of systems down sums Pr(NMCS > D) up to D = NAC, so it counts "
            "the probability of more than NAC systems down that its backorder distributions give; read "
            "these rows as no system available. They meet no availability target.",
            "warning",
        )
    ]
