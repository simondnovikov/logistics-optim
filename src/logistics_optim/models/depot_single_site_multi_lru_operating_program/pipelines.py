"""Model 9: the operating hours on any run of days, each item's pipelines on the evaluation day, and where each item's
stock starts.

Reference: Slay et al. (1996).
"""

from __future__ import annotations

import math
from bisect import bisect_right

from ...pipeline_start import ItemStart, PipelineStart, starting_stocks
from ...precision import DECIMAL_DIGITS, DECIMALS_RESOLVE_UP_TO
from .schema import (
    DepotSingleSiteMultiLRUOperatingProgramInput,
    LRUItem,
    OperatingPeriod,
)

Params = DepotSingleSiteMultiLRUOperatingProgramInput


# every double is a whole multiple of 2**-1074, so in that unit the running totals are exact integers
_UNIT_BITS = 1074


def _in_units(value: float) -> int:
    numerator, denominator = value.as_integer_ratio()
    return numerator << (_UNIT_BITS - denominator.bit_length() + 1)


class ProgramHours:
    """The fleet's operating hours on any run of days of one operating program,
    each in O(log periods): exact running totals of the hours before each
    period starts, so that a long program costs once, not once per item
    and pipeline."""

    def __init__(self, program: list[OperatingPeriod]) -> None:
        self.starts = [period.from_day for period in program]
        self.rates = [_in_units(period.operating_hours_per_day) for period in program]
        self.totals = [0]
        for index in range(1, len(program)):
            self.totals.append(
                self.totals[-1] + (self.starts[index] - self.starts[index - 1]) * self.rates[index - 1]
            )

    def _before(self, day: int) -> int:
        # hours of the days from 0 up to `day`, negative for the days before 0
        index = max(bisect_right(self.starts, day) - 1, 0)
        return self.totals[index] + (day - self.starts[index]) * self.rates[index]

    def units(self, first: int, last: int) -> int:
        """The hours of days `first` to `last`, both included, exactly, in
        units of 2**-1074 hours; 0 when `last` is before `first`."""
        return self._before(last + 1) - self._before(first) if last >= first else 0

    def __call__(self, first: int, last: int) -> float:
        """The hours of days `first` to `last`, both included, rounded once
        to a double (inf beyond its range); 0 when `last` is before `first`."""
        return _rounded(self.units(first, last), 1 << _UNIT_BITS)


def _rounded(numerator: int, denominator: int) -> float:
    """numerator / denominator rounded once to a double, inf beyond its range."""
    try:
        return numerator / denominator
    except OverflowError:
        return math.inf


def operating_hours(program: list[OperatingPeriod], first: int, last: int) -> float:
    """The fleet's operating hours on days `first` to `last`, both included:
    days before 0 have the day-0 period's hours, and the last period goes
    on for ever. 0 when `last` is before `first`."""
    return ProgramHours(program)(first, last)


def pipeline_means(item: LRUItem, hours: ProgramHours, day: int) -> dict[str, float]:
    """Mean (and variance) of the units in each pipeline at the end of
    `day` (T), demand being FF x FHP(k) x QPA on day k (3-26): in site
    repair, the site repair inductions of days T-BRT+1..T (3-27); in order
    and shipping, the depot inductions of days T-OST+1..T (3-28); and in depot
    repair at T-OST, the depot inductions of days T-OST-DRT+1..T-OST (3-29).
    `hours` is the program's `ProgramHours`. Each mean is formed exactly
    from the inputs and rounded once, so it is a double wherever its value
    is, however many hours its days have; a pipeline no removed unit goes into
    (a depot repair share of 0 or 1) is 0."""
    rate, rate_denominator = item.removals_per_operating_hour.as_integer_ratio()
    to_depot, share_denominator = item.depot_repair_share.as_integer_ratio()
    rate *= item.quantity_per_system
    denominator = rate_denominator * share_denominator << _UNIT_BITS
    ost = item.order_and_shipping_time

    def demand(share: int, first: int, last: int) -> float:
        return _rounded(rate * share * hours.units(first, last), denominator)

    return {
        "site_repair": demand(share_denominator - to_depot, day - item.site_repair_turnaround_time + 1, day),
        "order_and_shipping": demand(to_depot, day - ost + 1, day),
        "depot_repair": demand(to_depot, day - ost - item.depot_repair_and_transit_time + 1, day - ost),
    }


def _total(means: dict[str, float]) -> float:
    """The means' sum, rounded once; inf where it is beyond a double."""
    try:
        return math.fsum(means.values())
    except OverflowError:
        return math.inf


def largest_pipeline_mean(item: LRUItem, hours: ProgramHours, day: int) -> float:
    """The site's pipeline mean with no stock at the depot (3-30), the
    largest mean of any distribution the item's tables start from; inf
    where it is beyond a double."""
    return _total(pipeline_means(item, hours, day))


def pipeline_start(params: Params) -> PipelineStart:
    """Where the list starts (`logistics_optim.pipeline_start`), by item
    name: an item's total stock, which its table splits between the depot
    and the site."""
    hours = ProgramHours(params.operating_program)
    items = []
    for item in params.items:
        name, on = item.item_name, item.start_at_pipeline_mean
        mean = largest_pipeline_mean(item, hours, params.evaluation_day) if on else 0.0
        items.append(ItemStart(name, on, {name: mean}, {name: item.unit_price}, max_stock_level=item.max_stock_level))
    return starting_stocks(items, params.cost_cap)


def _check_mean(item: LRUItem, mean: float, day: int, *, raised_precision: bool) -> None:
    if not math.isfinite(mean):
        raise ValueError(
            f"{item.item_name}: the mean number of units in its pipeline on day {day} is beyond the range of a "
            "double: its removals per operating hour times the operating hours of the days its pipelines reach back to"
        )
    if raised_precision and mean > DECIMALS_RESOLVE_UP_TO:
        raise ValueError(
            f"{item.item_name}: the mean number of units in its pipeline on day {day}, {mean!r}, is above "
            f"{DECIMALS_RESOLVE_UP_TO:g}, where {DECIMAL_DIGITS}-digit arithmetic cannot subtract a backorder "
            "probability of 1 from expected backorders of that size; compute it without raised precision"
        )


def item_pipeline_means(params: Params, *, raised_precision: bool = False) -> dict[str, dict[str, float]]:
    """`pipeline_means` of every item on the evaluation day, by name;
    `ValueError` if one of them cannot be computed from (`check_computable`)."""
    hours = ProgramHours(params.operating_program)
    means = {item.item_name: pipeline_means(item, hours, params.evaluation_day) for item in params.items}
    for item in params.items:
        _check_mean(item, _total(means[item.item_name]), params.evaluation_day, raised_precision=raised_precision)
    return means


def check_computable(params: Params, *, raised_precision: bool = False) -> None:
    """`ValueError` if no table can be computed for this input: some item's
    pipeline mean is not a finite number or, with `raised_precision`, is
    above `DECIMALS_RESOLVE_UP_TO`, beyond which `DECIMAL_DIGITS`-digit
    arithmetic does not resolve the recursions' subtractions."""
    item_pipeline_means(params, raised_precision=raised_precision)


def raised_precision_needed(params: Params, item: LRUItem, *, raised_precision: bool = False) -> bool:
    """Whether the item's tables are computed in `DECIMAL_DIGITS`-digit
    arithmetic: only when asked. Doubles compute every row from its
    definition, which keeps its relative precision at any mean."""
    return raised_precision
