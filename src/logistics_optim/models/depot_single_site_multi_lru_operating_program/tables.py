"""Model 9: an item's tables at the depot, at the site and of its best split between the two, and the expected number of
systems down that the items' confidences give.

Reference: Slay et al. (1996).
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from itertools import accumulate

import numpy as np
import pandas as pd

from ...precision import decimal_context
from ...tails import log_at_most, negative_binomial_backorder_moments
from ..depot_multi_site_single_lru.compute import (
    empty_pipeline_table,
    negative_binomial_table,
)
from ..single_site_single_lru.compute import backorder_table
from ..single_site_single_lru.schema import SingleSiteSingleLRUInput
from .pipelines import (
    Params,
    ProgramHours,
    _check_mean,
    _total,
    item_pipeline_means,
    pipeline_means,
)
from .schema import LRUItem


def log_confidence_columns(number_of_systems: int) -> list[str]:
    """`log_confidence_<D>` for D = 0..number_of_systems: an item table's
    ln Pr(NMCS_l <= D)."""
    return [f"log_confidence_{d}" for d in range(number_of_systems + 1)]


def _log(value: Decimal) -> Decimal:
    """ln of a probability in the active decimal context, minus infinity for 0."""
    return value.ln() if value > 0 else Decimal("-Infinity")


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
