"""Model 9: each item's pipelines on the evaluation day under an operating
program that changes from day to day, the best split of its spares between
the depot and the site, and the shopping list of spares that lowers the
expected number of systems down under full cannibalization.

Reference: Slay et al. (1996), equations (3-1)-(3-31) for the pipelines
and backorders, (4-1)-(4-8) and (4-13) for availability with
cannibalization, (4-19)-(4-20) for the greedy shopping list, and Section
2.2.3 for the depot/site split.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping
from decimal import Decimal, localcontext
from itertools import accumulate, pairwise

import numpy as np
import pandas as pd

from ...availability import in_range_check
from ...checks import Check, out_of_range
from ...pipeline_start import (
    ItemStart,
    PipelineStart,
    pay_for_start,
    start_checks,
    starting_stocks,
)
from ...precision import DECIMAL_DIGITS, DECIMALS_RESOLVE_UP_TO, decimal_context
from ...tails import levels_beyond, log_at_most, negative_binomial_backorder_moments
from ..depot_multi_site_single_lru.compute import (
    empty_pipeline_table,
    least_backorders,
    most_relative_excess,
    most_variance_excess,
    negative_binomial_table,
    variance_below_mean,
)
from ..single_site_multi_lru.compute import (
    allocation_rows,
    allocation_steps,
    least_levels,
)
from ..single_site_single_lru.compute import (
    DECIMAL_TABLE_ROW_WORK,
    LEVEL_BEYOND_WORK,
    SUMMED_ROW_WORK,
    as_work,
    backorder_table,
    finite_or_inf,
)
from ..single_site_single_lru.compute import (
    basket_for_availability_targets as _basket_for_availability_targets,
)
from ..single_site_single_lru.schema import SingleSiteSingleLRUInput
from .schema import (
    DepotSingleSiteMultiLRUOperatingProgramInput,
    LRUItem,
    OperatingPeriod,
    depot_stock_column,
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


def log_confidence_columns(number_of_systems: int) -> list[str]:
    """`log_confidence_<D>` for D = 0..number_of_systems: an item table's
    ln Pr(NMCS_l <= D)."""
    return [f"log_confidence_{d}" for d in range(number_of_systems + 1)]


def _log(value: Decimal) -> Decimal:
    """ln of a probability in the active decimal context, minus infinity for 0."""
    return value.ln() if value > 0 else Decimal("-Infinity")


def _decimals(log_values: np.ndarray) -> np.ndarray:
    """The logarithms as `Decimal`s: a double converts exactly."""
    return np.array([[Decimal(value) for value in row] for row in log_values], dtype=object).reshape(
        log_values.shape
    )


def _log_gains(log_values: np.ndarray) -> np.ndarray:
    """Each row's change in the logarithms to the next row, as doubles; of
    `Decimal`s, formed in 50-digit decimal and rounded once, so that two
    close logarithms do not lose their common digits to rounding first."""
    if log_values.dtype != object:
        with np.errstate(invalid="ignore"):
            return np.diff(log_values, axis=0)
    gains = np.empty((max(len(log_values) - 1, 0), log_values.shape[1]))
    with localcontext(decimal_context()):
        for row, (before, after) in enumerate(pairwise(_decimals(log_values))):
            gains[row] = [
                float(b - a) if a.is_finite() and b.is_finite() else float(b) - float(a)
                for a, b in zip(before, after)
            ]
    return gains


def _exp(log_value: float | Decimal) -> float:
    """exp as a double, `inf` beyond the largest; of a `Decimal`, taken in
    decimal and rounded once."""
    if isinstance(log_value, Decimal):
        with localcontext(decimal_context()):
            return float(log_value.exp())
    try:
        return math.exp(log_value)
    except OverflowError:
        return math.inf


def depot_table(params: Params, item: LRUItem, *, raised_precision: bool = False) -> pd.DataFrame:
    """The depot's backorders at T-OST for depot stock 0..max_stock_level:
    Model 1's `backorder_table` for a Poisson depot repair pipeline (3-4,
    3-29), whose `expected_backorders` and `backorder_variance` are
    DEBO(s_0) and VDBO(s_0) (3-18)-(3-25). With no units in depot repair,
    both are 0 at every depot stock. At raised precision the values are
    `Decimal`s."""
    means = pipeline_means(item, ProgramHours(params.operating_program), params.evaluation_day)
    return _depot_table(item, means, raised_precision)


def _depot_table(item: LRUItem, means: dict[str, float], in_decimal: bool) -> pd.DataFrame:
    mean = means["depot_repair"]
    if mean > 0:
        depot = SingleSiteSingleLRUInput(
            demand_rate=mean,
            repair_turnaround_time=1.0,
            unit_price=item.unit_price,
            max_stock_level=item.max_stock_level,
            item_name=item.item_name,
        )
        return backorder_table(depot, raised_precision=in_decimal, decimal_values=in_decimal)
    zero = Decimal(0) if in_decimal else 0.0
    return pd.DataFrame(
        {"expected_backorders": zero, "backorder_variance": zero},
        index=pd.RangeIndex(item.max_stock_level + 1, name="stock_level"),
    )


def site_table(
    params: Params,
    item: LRUItem,
    depot_stock: int,
    depot_ebo: float,
    depot_vbo: float,
    max_stock_level: int,
    *,
    raised_precision: bool = False,
) -> pd.DataFrame:
    """The site's backorder table for site stock 0..max_stock_level when
    the depot holds `depot_stock`, whose backorders at T-OST have mean
    `depot_ebo` and variance `depot_vbo` (in their arithmetic). The site's
    pipeline has mean BRpipe + OSpipe + DEBO (3-30) and variance VBRpipe +
    VOSpipe + VDBO (3-31), and is taken (3-15):
    - as Poisson under `metric`, and under `vari-metric` when the depot
      holds no stock: Model 1's `backorder_table`;
    - as negative binomial under `vari-metric` when the depot holds stock:
      Model 3's `negative_binomial_table`;
    - as Poisson again where the depot's variance does not come out above
      its mean although it holds stock, equal as doubles at a very deep depot
      stock or a tiny depot pipeline;
    - as empty (Model 3's `empty_pipeline_table`) where the mean is not
      positive.
    `p` is the pipeline's distribution and Pr(BO <= k) at site stock s is
    Pr(pipeline <= s + k) (3-16, 3-17)."""
    means = pipeline_means(item, ProgramHours(params.operating_program), params.evaluation_day)
    return _site_table(params, item, means, raised_precision, depot_stock, depot_ebo, depot_vbo, max_stock_level)


def _site_table(
    params: Params,
    item: LRUItem,
    means: dict[str, float],
    in_decimal: bool,
    depot_stock: int,
    depot_ebo: float,
    depot_vbo: float,
    max_stock_level: int,
) -> pd.DataFrame:
    with localcontext(decimal_context()):
        mean, _ = _site_moments(means, depot_ebo, depot_vbo)
        if mean <= 0:
            return empty_pipeline_table(item.item_name, mean, item.unit_price, max_stock_level)
        excess = _site_excess(params, depot_stock, mean, depot_ebo, depot_vbo)
        if excess == 0:
            poisson = SingleSiteSingleLRUInput(
                demand_rate=float(mean),
                repair_turnaround_time=1.0,
                unit_price=item.unit_price,
                max_stock_level=max_stock_level,
                item_name=item.item_name,
            )
            return backorder_table(poisson, raised_precision=in_decimal, decimal_values=in_decimal)
        return negative_binomial_table(item.item_name, mean, excess, item.unit_price, max_stock_level)


def _site_moments(means: dict[str, float], depot_ebo: float, depot_vbo: float) -> tuple[float, float]:
    """The site's pipeline mean (3-30) and variance (3-31), in the
    arithmetic of the depot's."""
    number = type(depot_ebo)
    local = number(means["site_repair"]) + number(means["order_and_shipping"])
    return local + depot_ebo, local + depot_vbo


def _site_excess(params: Params, depot_stock: int, mean: float, depot_ebo: float, depot_vbo: float) -> float:
    """The variance-to-mean ratio, less 1, the site's pipeline, of positive
    mean, is taken with (`site_table`): 0 where it is taken as Poisson. The
    site repair and order-and-shipping pipelines add the same to the variance
    and the mean, so it is (VDBO - DEBO) / mean."""
    if params.approximation == "metric" or depot_stock == 0:
        return 0
    return max((depot_vbo - depot_ebo) / mean, 0)


def item_table(params: Params, item: LRUItem, *, raised_precision: bool = False) -> pd.DataFrame:
    """The item on the evaluation day, for total stock N = 0..max_stock_level
    (index `stock_level`): the split of N between the depot and the site
    with the fewest expected backorders at the site, trying every split
    (Section 2.2.3; of equal ones, the least depot stock), and at that
    split:
    - `depot_stock_level` and `site_stock_level`;
    - `expected_backorders` at the site;
    - `pipeline_mean` and `pipeline_variance` of the site's pipeline, and
      `depot_expected_backorders` and `depot_backorder_variance` at T-OST;
    - `log_confidence_<D>` for D = 0..number_of_systems: ln Pr(NMCS_l <=
      D) = ln Pr(BO_l <= D x QPA_l) (4-4), the logarithm of the
      probability that the item's backorders hold at most D systems down
      when spares are cannibalized, kept as a logarithm since the items'
      confidences are multiplied (4-5); minus infinity where the
      probability is 0.
    In doubles every row of the site's tables is summed from its definition
    (`logistics_optim.tails`), and each confidence's logarithm is taken from
    the smaller of it and its complement, and from the logarithms of the
    probabilities where it is below the range of a double
    (`logistics_optim.tails.log_at_most`). At raised precision every column
    but `item`, `unit_price` and the two stock levels holds `Decimal`s, the
    logarithms included.
    `ValueError` if the item's table cannot be computed."""
    means = pipeline_means(item, ProgramHours(params.operating_program), params.evaluation_day)
    _check_mean(item, _total(means), params.evaluation_day, raised_precision=raised_precision)
    return _item_table(params, item, means, raised_precision)


def _item_table(params: Params, item: LRUItem, means: dict[str, float], in_decimal: bool) -> pd.DataFrame:
    depot = _depot_table(item, means, in_decimal)
    splits = list(zip(depot["expected_backorders"], depot["backorder_variance"], strict=True))
    if in_decimal:
        with localcontext(decimal_context()):
            rows = _decimal_rows(params, item, means, splits)
            moments = [_site_moments(means, *split) for split in splits]
    else:
        rows = _double_rows(params, item, means, splits)
        moments = [_site_moments(means, *split) for split in splits]
    columns = [
        "depot_stock_level",
        "site_stock_level",
        "expected_backorders",
        "pipeline_mean",
        "pipeline_variance",
        "depot_expected_backorders",
        "depot_backorder_variance",
        *log_confidence_columns(params.number_of_systems),
    ]
    values = [
        [best, total - best, ebo, *moments[best], *splits[best], *confidences]
        for total, (best, ebo, confidences) in enumerate(rows)
    ]
    index = pd.RangeIndex(item.max_stock_level + 1, name="stock_level")
    if in_decimal:
        table = pd.DataFrame(values, columns=columns, index=index)
    else:
        table = pd.DataFrame(np.array(values, dtype=float), columns=columns, index=index)
        table[columns[:2]] = table[columns[:2]].astype(int)
    table.insert(0, "item", item.item_name)
    table.insert(1, "unit_price", item.unit_price)
    return table


def _double_rows(
    params: Params, item: LRUItem, means: dict[str, float], splits: list[tuple[float, float]]
) -> list[tuple[int, float, np.ndarray]]:
    """For each total stock, the depot stock of its best split, the
    expected backorders there and ln Pr(NMCS_l <= D) for every D, in
    doubles, given the depot's EBO and VBO at each depot stock (`splits`)."""
    top, quantity_per_system = item.max_stock_level, item.quantity_per_system
    reach = params.number_of_systems * quantity_per_system
    # the expected backorders at the site of total stock t with s_0 at the depot, none for t below s_0
    backorders = np.full((top + 1, top + 1), np.inf)
    distributions, tables = [], []
    for depot_stock, split in enumerate(splits):
        mean, _ = _site_moments(means, *split)
        excess = _site_excess(params, depot_stock, mean, *split) if mean > 0 else 0
        distributions.append((max(mean, 0.0), excess))
        table = negative_binomial_backorder_moments(max(mean, 0.0), excess, 0, top - depot_stock + reach + 1)
        tables.append(table)
        backorders[depot_stock, depot_stock:] = table.ebo[: top - depot_stock + 1]
    # of equal ones the first, the least depot stock
    best = np.argmin(backorders, axis=0).tolist()
    log_confidences = {chosen: log_at_most(*distributions[chosen], tables[chosen]) for chosen in set(best)}
    return [
        (
            chosen,
            backorders[chosen, total],
            log_confidences[chosen][total - chosen :: quantity_per_system][: params.number_of_systems + 1],
        )
        for total, chosen in enumerate(best)
    ]


def _decimal_rows(
    params: Params, item: LRUItem, means: dict[str, float], splits: list[tuple[Decimal, Decimal]]
) -> list[tuple[int, Decimal, list[Decimal]]]:
    """`_double_rows` from the recursions, in the active decimal context."""
    top, quantity_per_system = item.max_stock_level, item.quantity_per_system
    reach = params.number_of_systems * quantity_per_system
    ebos, cdfs = [], []
    for depot_stock, split in enumerate(splits):
        table = _site_table(params, item, means, True, depot_stock, *split, top - depot_stock + reach)
        ebos.append(table["expected_backorders"].tolist())
        # Pr(pipeline <= x), summed from the left (3-17)
        cdfs.append(list(accumulate(table["p"].tolist())))
    rows = []
    for total in range(top + 1):
        best = min(range(total + 1), key=lambda depot_stock: ebos[depot_stock][total - depot_stock])
        site = total - best
        confidences = [_log(cdfs[best][site + d * quantity_per_system]) for d in range(params.number_of_systems + 1)]
        rows.append((best, ebos[best][site], confidences))
    return rows


def item_tables(params: Params, *, raised_precision: bool = False) -> dict[str, pd.DataFrame]:
    """`item_table` for every item, by name; `ValueError`, before any is
    computed, if one of them cannot be (`check_computable`). Each item's
    pipeline means are computed once, and items with the same pipelines,
    quantity per system and highest stock level share one table, each with
    its own name and price."""
    means = item_pipeline_means(params, raised_precision=raised_precision)
    tables: dict[str, pd.DataFrame] = {}
    computed: dict[tuple, pd.DataFrame] = {}
    for item in params.items:
        key = _table_key(item, means[item.item_name])
        if key in computed:
            table = computed[key].assign(item=item.item_name, unit_price=item.unit_price)
        else:
            table = computed[key] = _item_table(params, item, means[item.item_name], raised_precision)
        tables[item.item_name] = table
    return tables


def _table_key(item: LRUItem, means: dict[str, float]) -> tuple:
    """What the numbers of an item's table depend on, its name and price aside."""
    return (*means.values(), item.quantity_per_system, item.max_stock_level)


def expected_systems_down(log_at_most: np.ndarray) -> float:
    """ENMCS = sum over D = 0..NAC of 1 - Pr(NMCS <= D) (4-7, 4-8 with N =
    NAC + 1 as in 4-13), from `log_at_most`, ln Pr(NMCS <= D): the summed
    logarithms of the items' confidences (4-5, 4-15), exponentiated only
    here, as `-expm1` so that values near full availability keep their
    digits (`Decimal`s are rounded to doubles just before it)."""
    return float(np.sum(-np.expm1(np.asarray(log_at_most, dtype=float))))


def shopping_list(
    item_tables: dict[str, pd.DataFrame],
    number_of_systems: int,
    cost_cap: float,
    *,
    least_stocks: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """The greedy ENMCS heuristic (Section 4.2.2): from no spares, or the
    stocks of `least_stocks` by item name, buy one
    spare at a time of the item with the largest B_j / c_j, where B_j =
    sum over D of W_D x (ln Pr(NMCS_j <= D | s_j + 1) - ln Pr(NMCS_j <= D |
    s_j)) (4-19) and W_D = Pr(NMCS <= D) for the spares bought so far
    (4-20), recomputed after every buy. Of equal ratios, the first item.
    Every W_D of a step is divided by the step's largest, Pr(NMCS <= NAC),
    before B_j is formed: dividing them all by one positive number leaves
    the ranking of the items as it is, and keeps the weights representable
    where Pr(NMCS <= D) is below the smallest double at every D.

    Takes per-item tables (`item_table`'s shape: `unit_price`,
    `depot_stock_level`, `expected_backorders` and `log_confidence_0` ..
    `log_confidence_<number_of_systems>`, index the item's total stock,
    in doubles or `Decimal`s), not the schema, so it runs on tables
    computed any other way. Where any table is in `Decimal`s, the
    logarithms (every item's, a double converting exactly) are summed and
    differenced in 50-digit decimal, and each is rounded to a double only
    at the exp that needs its plain value: the weights, ENMCS and
    `marginal_value`. Each item's changes in its logarithms from one spare
    to the next are formed in decimal and rounded once.

    `cumulative_cost` and `cost_cap` count what is bought above
    `least_stocks`. One row per step (index `step`, step 0 buying nothing):
    `item_purchased`, `marginal_value` (its B_j / c_j, formed in
    logarithms, ln |B_j| being the scaled benefit's plus ln Pr(NMCS <=
    NAC), and exponentiated last: 0 only where it is smaller in magnitude
    than the smallest positive double, `inf` where it is beyond the
    largest), `scaled_marginal_value` (its B_j / c_j with the scaled
    weights, what the items are ranked by; 0 or below where no item's B_j
    is positive, `inf` where it is beyond the largest double), `cumulative_cost`,
    `expected_backorders` (the items' sum at their splits),
    `availability` (1 - ENMCS / NAC, 4-2), `expected_systems_down`
    (ENMCS) and, per item, `stock_level_<item>` (its total) and
    `stock_level_<item>_depot` (of which at the depot).

    Stops after the step whose cost reaches `cost_cap`, or when every item
    has reached the last stock level of its table."""
    if cost_cap <= 0:
        raise ValueError("cost_cap must be positive")
    if not item_tables:
        raise ValueError("item_tables must not be empty")
    least = least_levels(least_stocks, item_tables)
    for name, table in item_tables.items():
        if least[name] >= len(table):
            raise ValueError(f"{name}: its least stock, {least[name]}, is above its table's last, {len(table) - 1}")
    # an item's table from its least stock on is that of an item starting there
    item_tables = {name: table.iloc[least[name] :] for name, table in item_tables.items()}
    columns = log_confidence_columns(number_of_systems)
    names = list(item_tables)
    values = [table[columns].to_numpy() for table in item_tables.values()]
    gains = [_log_gains(value) for value in values]
    # where any item is in decimal, the logarithms stay decimal up to each exp: a double
    # item's table stays in doubles, and only its current row is converted (exactly)
    in_decimal = any(value.dtype == object for value in values)
    logs = [value if value.dtype == object else value.astype(float) for value in values]

    def row(log: np.ndarray, level: int) -> np.ndarray:
        return _decimals(log[level : level + 1])[0] if in_decimal else log[level]

    ebos = [table["expected_backorders"].to_numpy(dtype=float) for table in item_tables.values()]
    prices = np.array([float(table["unit_price"].iloc[0]) for table in item_tables.values()])
    tops = np.array([len(table) - 1 for table in item_tables.values()])

    with localcontext(decimal_context()):
        log_prices = [Decimal(price).ln() if in_decimal else math.log(price) for price in prices]
        stock = np.zeros(len(names), dtype=int)
        current = np.array([ebo[0] for ebo in ebos])
        # each item's logarithms at its current stock, summed afresh at every step: a
        # running sum would keep the rounding of its largest terms long after they are gone
        log_rows = np.array([row(log, 0) for log in logs])
        # ln Pr(NMCS <= D) for D = 0..NAC
        log_at_most = log_rows.sum(axis=0)
        log_gains = np.array([gain[0] if len(gain) else np.zeros(len(columns)) for gain in gains])

        bought, marginal_values, scaled_values = [-1], [math.nan], [math.nan]
        total_costs, totals, downs = [0.0], [float(np.sum(current))], [expected_systems_down(log_at_most)]
        total_cost = 0.0
        while True:
            active = np.flatnonzero(stock < tops)
            if not len(active):
                break
            log_largest = log_at_most.max()
            if log_largest > -math.inf:
                weights = np.exp(np.asarray(log_at_most - log_largest, dtype=float))
            else:
                weights = np.zeros(len(columns))
            used = weights > 0
            benefit = log_gains[np.ix_(active, used)] @ weights[used]
            with np.errstate(over="ignore"):
                quotients = benefit / prices[active]
            best = int(np.argmax(quotients))
            choice, scaled_benefit = int(active[best]), float(benefit[best])

            log = logs[choice]
            stock[choice] += 1
            log_rows[choice] = row(log, stock[choice])
            log_at_most = log_rows.sum(axis=0)
            current[choice] = ebos[choice][stock[choice]]
            if stock[choice] < tops[choice]:
                log_gains[choice] = gains[choice][stock[choice]]
            total_cost += prices[choice]

            bought.append(choice)
            scaled_values.append(float(quotients[best]))
            if scaled_benefit:
                log_scaled = Decimal(abs(scaled_benefit)).ln() if in_decimal else math.log(abs(scaled_benefit))
                magnitude = _exp(log_scaled + log_largest - log_prices[choice])
                marginal_values.append(math.copysign(magnitude, scaled_benefit))
            else:
                marginal_values.append(0.0)
            total_costs.append(total_cost)
            totals.append(float(np.sum(current)))
            downs.append(expected_systems_down(log_at_most))
            if total_cost >= cost_cap:
                break

    steps = len(bought)
    increments = np.zeros((steps, len(names)), dtype=int)
    increments[np.arange(1, steps), bought[1:]] = 1
    stock_levels = np.cumsum(increments, axis=0)
    down = np.array(downs)
    table = pd.DataFrame(
        {
            "item_purchased": [None] + [names[i] for i in bought[1:]],
            "marginal_value": marginal_values,
            "scaled_marginal_value": scaled_values,
            "cumulative_cost": total_costs,
            "expected_backorders": totals,
            "availability": 1 - down / number_of_systems,
            "expected_systems_down": down,
        },
        index=pd.RangeIndex(steps, name="step"),
    )
    depot = {name: table_["depot_stock_level"].to_numpy(dtype=int) for name, table_ in item_tables.items()}
    stocks = pd.DataFrame(
        {f"stock_level_{name}": least[name] + stock_levels[:, j] for j, name in enumerate(names)}
        | {depot_stock_column(name): depot[name][stock_levels[:, j]] for j, name in enumerate(names)},
        index=table.index,
    )
    return pd.concat([table, stocks], axis=1)


def analytic_shopping_list(params: Params, *, raised_precision: bool = False) -> pd.DataFrame:
    """`shopping_list(item_tables(params), params.number_of_systems,
    params.cost_cap)`, at raised precision if asked; `ValueError` before
    anything is computed if the input cannot be (`check_computable`). An
    item with `start_at_pipeline_mean` starts from `pipeline_start`'s stock,
    which the costs and `cost_cap` count."""
    tables = item_tables(params, raised_precision=raised_precision)
    start = pipeline_start(params)
    least = {name: start.stocks[name][name] for name in tables}
    table = shopping_list(tables, params.number_of_systems, params.cost_cap - start.cost, least_stocks=least)
    return pay_for_start(table, start.cost)


def table_rows(params: Params, *, raised_precision: bool = False) -> int:
    """The most rows `analytic_shopping_list` can have, known without
    computing it: Model 2's `allocation_rows`, as the list buys one spare per
    step under the same rule for stopping, above the stocks it starts from."""
    levels, budget = _levels_to_buy(params)
    return allocation_rows([item.unit_price for item in params.items], levels, budget)


def _levels_to_buy(params: Params) -> tuple[list[int], float]:
    """How many spares of each item the list can buy, and what `cost_cap`
    leaves for them after the start."""
    start = pipeline_start(params)
    levels = [item.max_stock_level - start.stocks[item.item_name][item.item_name] for item in params.items]
    return levels, params.cost_cap - start.cost


# In the unit of Model 1's `work`, measured on one machine: building a site
# table (its rows are Model 1's), and each candidate split, confidence and logarithm of an item table
SITE_TABLE_WORK = 450.0
SPLIT_WORK = 0.5
CONFIDENCE_WORK = 1.0
# a 50-digit logarithm takes 4 to 80 microseconds, by its argument
DECIMAL_LOG_WORK = 30.0
ITEM_WORK = 2000.0
# each period of the operating program, once: its running total of hours
PERIOD_WORK = 2.0
# a step of the shopping list, and each item's benefit within it per D; where
# any item is in decimal, the step's decimal logarithm and exp, and its decimal
# sums and differences per item and D
STEP_WORK = 60.0
BENEFIT_WORK = 0.02
DECIMAL_STEP_WORK = 60.0
DECIMAL_BENEFIT_WORK = 0.2
RUN_WORK = 2000.0


def _site_pipeline_bounds(params: Params, means: dict[str, float], top: float) -> tuple[float, float]:
    """At most the least mean the site's pipeline can have at any depot
    stock up to `top`, and at least its largest variance-to-mean ratio, 1 +
    (VDBO - DEBO) / (BRpipe + OSpipe + DEBO), bounded as in Model 3."""
    depot = means["depot_repair"]
    least = means["site_repair"] + means["order_and_shipping"] + least_backorders(depot, top)
    if params.approximation == "metric":
        return least, 1.0
    most = most_relative_excess(depot)
    if least > 0:
        most = min(most, most_variance_excess(depot, top) / least)
    return least, 1 + most


def _item_work(params: Params, item: LRUItem, means: dict[str, float], in_decimal: bool) -> float:
    top = as_work(item.max_stock_level)
    systems = as_work(params.number_of_systems)
    reach = systems * as_work(item.quantity_per_system)
    confidences = (top + 1) * (systems + 1)
    rows = (top + 1) * (top + 2) / 2 + (top + 1) * reach
    if in_decimal:
        tables = rows * DECIMAL_TABLE_ROW_WORK
    else:
        least, ratio = _site_pipeline_bounds(params, means, top)
        beyond = levels_beyond(_total(means), ratio, top + reach + 1, least_mean=least)
        # each row's logarithm in `log_at_most` too, at most once more
        tables = 2 * rows * SUMMED_ROW_WORK + (top + 1) * beyond * LEVEL_BEYOND_WORK
    return (
        ITEM_WORK
        + (top + 1) * SITE_TABLE_WORK
        + tables
        + (top + 1) * (top + 2) / 2 * SPLIT_WORK
        + confidences * (CONFIDENCE_WORK + (DECIMAL_LOG_WORK if in_decimal else 0.0))
    )


def work(params: Params, *, raised_precision: bool = False) -> float:
    """An upper bound, up to the constants measured for it, on the
    elementary steps `analytic_shopping_list(params,
    raised_precision=raised_precision)` takes, known without running it.
    Each item (of items that share a table, the first) tabulates a site table for every depot stock 0..s^max, of
    s^max - s_0 + NAC x QPA + 1 rows, tries every split of every total, and
    holds NAC + 1 confidences per total; the operating program's running
    totals of hours are built once, over every period, and each item's
    pipeline means looked up in them; each step of the list forms every
    item's benefit over NAC + 1 values of D (and, at raised
    precision, the logarithms' decimal sums), for at most Model 2's
    `allocation_steps` steps."""
    hours = ProgramHours(params.operating_program)
    distinct = {}
    for item in params.items:
        means = pipeline_means(item, hours, params.evaluation_day)
        distinct.setdefault(_table_key(item, means), (item, means))
    items = sum(_item_work(params, item, means, raised_precision) for item, means in distinct.values())
    items += (len(params.items) - len(distinct)) * ITEM_WORK
    levels, budget = _levels_to_buy(params)
    levels = [as_work(level) for level in levels]
    steps = min(allocation_steps([item.unit_price for item in params.items], levels, budget), sum(levels) + 1)
    benefits = len(params.items) * (as_work(params.number_of_systems) + 1)
    per_step = STEP_WORK + BENEFIT_WORK * benefits
    if raised_precision:
        per_step += DECIMAL_STEP_WORK + DECIMAL_BENEFIT_WORK * benefits
    periods = len(params.operating_program) * PERIOD_WORK
    return finite_or_inf(RUN_WORK + periods + items + steps * per_step)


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
    findings = out_of_range(table, {"expected_backorders": (0.0, None), "availability": (None, 1.0)})
    rises = table["expected_backorders"].astype(float).diff() > 0
    if rises.any():
        findings.append(
            f"expected_backorders goes up at {int(rises.sum())} of {len(table) - 1} steps, the first at step "
            f"{rises.idxmax()}."
        )
    change = table["availability"].diff()
    rounding = (change < 0) & (change >= -ROUNDING_FALL)
    if rounding.any():
        findings.append(
            f"availability goes down by at most {ROUNDING_FALL:g} at {int(rounding.sum())} of {len(table) - 1} "
            f"steps, the first at step {rounding.idxmax()}."
        )
    checks = []
    if findings:
        if raised_precision:
            decision = (
                f"These steps lie below what the item tables' recursions resolve even in {DECIMAL_DIGITS}-digit "
                "arithmetic, or below a double's resolution of availability near 1. Computed without raised "
                "precision, the tables' rows are summed from their definitions, which resolve them; or read them as "
                "no backorders and full availability"
                f"{'' if pipeline_start(params).on else ', or lower cost_cap'}."
            )
            checks += [Check("postcheck", "all items", finding, decision, "warning") for finding in findings]
        else:
            decision = (
                "This is rounding residue of double-precision arithmetic where the true value is close to its "
                f"bound. Computing this model at raised precision ({DECIMAL_DIGITS} digits) removes it."
            )
            checks += [Check("postcheck", "all items", finding, decision, "warning", True) for finding in findings]
    checks += _depot_variance_checks(params, table, raised_precision=raised_precision)
    falls = change < -ROUNDING_FALL
    if falls.any():
        checks.append(
            Check(
                "postcheck",
                "all items",
                f"availability goes down by more than {ROUNDING_FALL:g} at {int(falls.sum())} of "
                f"{len(table) - 1} steps, the first at step {falls.idxmax()}.",
                "The shopping list ranks spares by the source's first-order estimate of their benefit (4-19), "
                "and splits each item's spares to minimize its expected backorders, not its systems down; a "
                "row before such a step reaches its availability for less.",
                "warning",
            )
        )
    scaled = table["scaled_marginal_value"].iloc[1:]
    flat = scaled <= 0
    full = 1 - table["availability"].shift(1).iloc[1:] <= ROUNDING_FALL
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
                f"No item's benefit per unit price is positive at {int((flat & ~full).sum())} of {len(table) - 1} "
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
                f"No item's benefit per unit price is positive at {int((flat & full).sum())} of {len(table) - 1} "
                f"steps where availability is already within {ROUNDING_FALL:g} of 1, the first at step "
                f"{(flat & full).idxmax()}.",
                "No spare raises availability there by what this arithmetic resolves; which item the list buys "
                "at those steps is arbitrary.",
                "info",
            )
        )
    if raised_precision:
        unresolved = _unresolved_steps(params, table)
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
                    f"to rank the items by at {int(steps.sum())} of {len(table) - 1} steps where {where}, the first "
                    f"at step {steps.idxmax()}.",
                    "Where more than one item is still below its max_stock_level, rounding in the items' confidences "
                    f"can decide which one the list buys{consequence}. Computed without raised precision, the "
                    "confidences are summed from their definitions, which resolves benefits down to the range of a "
                    "double.",
                    level,
                )
            )
    overflow = np.isposinf(scaled.astype(float))
    if overflow.any():
        checks.append(
            Check(
                "postcheck",
                "all items",
                f"The best benefit per unit price is beyond the largest double at {int(overflow.sum())} of "
                f"{len(table) - 1} steps, the first at step {overflow.idxmax()}: a unit price is that much smaller "
                "than the benefit of its spare.",
                "Those items' ratios are all infinite there, so the list buys the first of them listed, whichever "
                "is best. Give unit_price and cost_cap in a larger unit (thousands, say): every ratio is divided "
                "by the same factor, so the ranking is the source's and the ratios are representable.",
                "warning",
            )
        )
    checks += _below_zero_checks(params, table)
    if not [check for check in checks if check.level == "warning" and not _is_below_zero(check)]:
        checks.insert(0, in_range_check(table, "all items"))
    underflow = (table["marginal_value"].iloc[1:] == 0) & (scaled != 0)
    if underflow.any():
        checks.append(
            Check(
                "postcheck",
                "all items",
                f"marginal_value is smaller in magnitude than the smallest positive double at {int(underflow.sum())} "
                f"of {len(table) - 1} steps, the first at step {underflow.idxmax()}, and is stored as 0 there.",
                "The list ranks the items by scaled_marginal_value, the same benefit with every weight divided by "
                "the step's probability of at most number_of_systems systems down: the order is the same, and "
                "it stays representable.",
                "info",
            )
        )
    return checks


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


def basket_for_availability_targets(table: pd.DataFrame, availability_targets: list[float]) -> pd.DataFrame:
    """Model 1's function of the same name on the `availability` column of
    `shopping_list` (1 - ENMCS / NAC under cannibalization), with the
    output's `stock_level` column renamed to `step`: for each target, the
    first (cheapest) step of the list that reaches it, one row per target,
    with `achieved_availability`."""
    return _basket_for_availability_targets(table, availability_targets).rename(columns={"stock_level": "step"})
