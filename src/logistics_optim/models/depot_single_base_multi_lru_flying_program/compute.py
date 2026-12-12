"""Model 9: each item's pipelines on the evaluation day under a flying
program that changes from day to day, the best split of its spares between
the depot and the base, and the shopping list of spares that lowers the
expected number of systems down under full cannibalization.

Reference: Slay et al. (1996), equations (3-1)-(3-31) for the pipelines
and backorders, (4-1)-(4-8) and (4-13) for availability with
cannibalization, (4-19)-(4-20) for the greedy shopping list, and Section
2.2.3 for the depot/base split.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from itertools import accumulate

import numpy as np
import pandas as pd

from ...checks import Check, out_of_range
from ..depot_multi_base_single_lru.compute import (
    empty_pipeline_table,
    negative_binomial_table,
)
from ..single_base_multi_lru.compute import allocation_steps
from ..single_base_multi_lru.compute import table_rows as _model_2_table_rows
from ..single_base_single_lru.compute import (
    DECIMAL_DIGITS,
    RAISED_PRECISION_ABOVE,
    as_work,
    backorder_table,
    decimal_context,
    finite_or_inf,
)
from ..single_base_single_lru.schema import SingleBaseSingleLRUInput
from .schema import DepotSingleBaseMultiLRUFlyingProgramInput, FlyingPeriod, LRUItem

Params = DepotSingleBaseMultiLRUFlyingProgramInput


def flying_hours(program: list[FlyingPeriod], first: int, last: int) -> float:
    """The fleet's flying hours on days `first` to `last`, both included:
    days before 0 fly the day-0 period's hours, and the last period goes
    on for ever. 0 when `last` is before `first`."""
    hours = []
    for index, period in enumerate(program):
        start = max(first, period.from_day if index else first)
        end = min(last, program[index + 1].from_day - 1) if index + 1 < len(program) else last
        if end >= start:
            hours.append((end - start + 1) * period.flying_hours_per_day)
    return math.fsum(hours)


def pipeline_means(item: LRUItem, program: list[FlyingPeriod], day: int) -> dict[str, float]:
    """Mean (and variance) of the units in each pipeline at the end of
    `day` (T), demand being FF x FHP(k) x QPA on day k (3-26): in base
    repair, the base repair inductions of days T-BRT+1..T (3-27); in order
    and ship, the depot inductions of days T-OST+1..T (3-28); and in depot
    repair at T-OST, the depot inductions of days T-OST-DRT+1..T-OST (3-29)."""
    per_hour = item.failures_per_flying_hour * item.quantity_per_system
    ost = item.order_and_ship_time
    return {
        "base_repair": per_hour * (1 - item.nrts_share) * flying_hours(program, day - item.base_repair_time + 1, day),
        "order_and_ship": per_hour * item.nrts_share * flying_hours(program, day - ost + 1, day),
        "depot_repair": per_hour
        * item.nrts_share
        * flying_hours(program, day - ost - item.depot_repair_time + 1, day - ost),
    }


def largest_pipeline_mean(item: LRUItem, program: list[FlyingPeriod], day: int) -> float:
    """The base's pipeline mean with no stock at the depot (3-30), the
    largest mean of any distribution the item's tables start from."""
    return math.fsum(pipeline_means(item, program, day).values())


def check_computable(params: Params) -> None:
    """`ValueError` if no table can be computed for this input: some item's
    pipeline distribution starts from a probability of zero units that is
    not representable even in `DECIMAL_DIGITS`-digit arithmetic."""
    context = decimal_context()
    for item in params.items:
        mean = largest_pipeline_mean(item, params.flying_program, params.evaluation_day)
        if not Decimal(-mean).exp(context).is_normal(context) and mean > 0:
            raise ValueError(
                f"{item.item_name}: the mean number of units in its pipeline on day {params.evaluation_day}, "
                f"{mean:g}, is beyond the range of the recursions, which start from exp(-mean), even in "
                f"{DECIMAL_DIGITS}-digit arithmetic"
            )


def raised_precision_needed(params: Params, item: LRUItem, *, raised_precision: bool = False) -> bool:
    """Whether the item's tables are computed in `DECIMAL_DIGITS`-digit arithmetic."""
    mean = largest_pipeline_mean(item, params.flying_program, params.evaluation_day)
    return raised_precision or mean > RAISED_PRECISION_ABOVE


def confidence_columns(number_of_systems: int) -> list[str]:
    """`confidence_<D>` for D = 0..number_of_systems: an item table's
    Pr(NMCS_l <= D)."""
    return [f"confidence_{d}" for d in range(number_of_systems + 1)]


def depot_table(params: Params, item: LRUItem, *, raised_precision: bool = False) -> pd.DataFrame:
    """The depot's backorders at T-OST for depot stock 0..max_stock_level:
    Model 1's `backorder_table` for a Poisson depot repair pipeline (3-4,
    3-29), whose `expected_backorders` and `backorder_variance` are
    DEBO(s_0) and VDBO(s_0) (3-18)-(3-25). With no units in depot repair,
    both are 0 at every depot stock. At raised precision the values are
    `Decimal`s."""
    raised = raised_precision_needed(params, item, raised_precision=raised_precision)
    mean = pipeline_means(item, params.flying_program, params.evaluation_day)["depot_repair"]
    if mean > 0:
        depot = SingleBaseSingleLRUInput(
            arrival_rate=mean,
            mean_repair_time=1.0,
            unit_cost=item.unit_cost,
            max_stock_level=item.max_stock_level,
            item_name=item.item_name,
        )
        return backorder_table(depot, raised_precision=raised, decimal_values=raised)
    zero = Decimal(0) if raised else 0.0
    return pd.DataFrame(
        {"expected_backorders": zero, "backorder_variance": zero},
        index=pd.RangeIndex(item.max_stock_level + 1, name="stock_level"),
    )


def base_table(
    params: Params,
    item: LRUItem,
    depot_stock: int,
    depot_ebo: float,
    depot_vbo: float,
    max_stock_level: int,
    *,
    raised_precision: bool = False,
) -> pd.DataFrame:
    """The base's backorder table for base stock 0..max_stock_level when
    the depot holds `depot_stock`, whose backorders at T-OST have mean
    `depot_ebo` and variance `depot_vbo` (in their arithmetic). The base's
    pipeline has mean BRpipe + OSpipe + DEBO (3-30) and variance VBRpipe +
    VOSpipe + VDBO (3-31), and is taken (3-15):
    - as Poisson under `metric`, and under `vari-metric` when the depot
      holds no stock: Model 1's `backorder_table`;
    - as negative binomial under `vari-metric` when the depot holds stock:
      Model 3's `negative_binomial_table`;
    - as Poisson again where the variance-to-mean ratio comes out at most
      1 although the depot holds stock, which only rounding produces;
    - as empty (Model 3's `empty_pipeline_table`) where the mean is not
      positive.
    `p` is the pipeline's distribution and Pr(BO <= k) at base stock s is
    Pr(pipeline <= s + k) (3-16, 3-17)."""
    raised = raised_precision_needed(params, item, raised_precision=raised_precision)
    means = pipeline_means(item, params.flying_program, params.evaluation_day)
    with localcontext(decimal_context()):
        number = type(depot_ebo)
        local = number(means["base_repair"]) + number(means["order_and_ship"])
        mean, variance = local + depot_ebo, local + depot_vbo
        if mean <= 0:
            return empty_pipeline_table(item.item_name, mean, item.unit_cost, max_stock_level)
        ratio = variance / mean
        if params.approximation == "metric" or depot_stock == 0 or ratio <= 1:
            poisson = SingleBaseSingleLRUInput(
                arrival_rate=float(mean),
                mean_repair_time=1.0,
                unit_cost=item.unit_cost,
                max_stock_level=max_stock_level,
                item_name=item.item_name,
            )
            return backorder_table(poisson, raised_precision=raised, decimal_values=raised)
        return negative_binomial_table(item.item_name, mean, ratio, item.unit_cost, max_stock_level)


def item_table(params: Params, item: LRUItem, *, raised_precision: bool = False) -> pd.DataFrame:
    """The item on the evaluation day, for total stock N = 0..max_stock_level
    (index `stock_level`): the split of N between the depot and the base
    with the fewest expected backorders at the base, trying every split
    (Section 2.2.3; of equal ones, the least depot stock), and at that
    split:
    - `depot_stock_level` and `base_stock_level`;
    - `expected_backorders` at the base;
    - `pipeline_mean` and `pipeline_variance` of the base's pipeline, and
      `depot_expected_backorders` and `depot_backorder_variance` at T-OST;
    - `confidence_<D>` for D = 0..number_of_systems: Pr(NMCS_l <= D) =
      Pr(BO_l <= D x QPA_l) (4-4), the probability that the item's
      backorders hold at most D systems down when spares are cannibalized.
    In `Decimal`s where the item is computed at raised precision."""
    check_computable(params)
    raised = raised_precision_needed(params, item, raised_precision=raised_precision)
    top = item.max_stock_level
    reach = params.number_of_systems * item.quantity_per_system
    depot = depot_table(params, item, raised_precision=raised)
    means = pipeline_means(item, params.flying_program, params.evaluation_day)
    ebos, cdfs, moments = [], [], []
    with localcontext(decimal_context()):
        for depot_stock in range(top + 1):
            depot_ebo = depot.loc[depot_stock, "expected_backorders"]
            depot_vbo = depot.loc[depot_stock, "backorder_variance"]
            table = base_table(
                params, item, depot_stock, depot_ebo, depot_vbo, top - depot_stock + reach, raised_precision=raised
            )
            ebos.append(table["expected_backorders"].tolist())
            # Pr(pipeline <= x), summed from the left (3-17)
            cdfs.append(list(accumulate(table["p"].tolist())))
            number = type(depot_ebo)
            local = number(means["base_repair"]) + number(means["order_and_ship"])
            moments.append((local + depot_ebo, local + depot_vbo, depot_ebo, depot_vbo))

        rows = []
        for total in range(top + 1):
            best = 0
            for depot_stock in range(1, total + 1):
                if ebos[depot_stock][total - depot_stock] < ebos[best][total - best]:
                    best = depot_stock
            base = total - best
            rows.append(
                [best, base, ebos[best][base], *moments[best]]
                + [cdfs[best][base + d * item.quantity_per_system] for d in range(params.number_of_systems + 1)]
            )
    columns = [
        "depot_stock_level",
        "base_stock_level",
        "expected_backorders",
        "pipeline_mean",
        "pipeline_variance",
        "depot_expected_backorders",
        "depot_backorder_variance",
        *confidence_columns(params.number_of_systems),
    ]
    index = pd.RangeIndex(top + 1, name="stock_level")
    if raised:
        table = pd.DataFrame(rows, columns=columns, index=index)
    else:
        table = pd.DataFrame(np.array(rows, dtype=float), columns=columns, index=index)
        table[columns[:2]] = table[columns[:2]].astype(int)
    table.insert(0, "item", item.item_name)
    table.insert(1, "unit_cost", item.unit_cost)
    return table


def item_tables(params: Params, *, raised_precision: bool = False) -> dict[str, pd.DataFrame]:
    """`item_table` for every item, by name; `ValueError`, before any is
    computed, if one of them cannot be (`check_computable`)."""
    check_computable(params)
    return {item.item_name: item_table(params, item, raised_precision=raised_precision) for item in params.items}


def _log_confidences(table: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """ln Pr(NMCS_l <= D) for each stock level and D, as doubles; from
    `Decimal`s, the logarithm is taken in decimal and then rounded."""
    values = table[columns].to_numpy()
    if values.dtype == object:
        with localcontext(decimal_context()):
            return np.array(
                [[float(x.ln()) if x > 0 else -math.inf for x in row] for row in values], dtype=float
            ).reshape(values.shape)
    with np.errstate(divide="ignore"):
        return np.log(values.astype(float))


def expected_systems_down(log_confidence: np.ndarray) -> float:
    """ENMCS = sum over D = 0..NAC of 1 - Pr(NMCS <= D) (4-7, 4-8 with N =
    NAC + 1 as in 4-13), Pr(NMCS <= D) being exp of the summed logarithms
    of the items' confidences (4-5, 4-15)."""
    return float(np.sum(-np.expm1(log_confidence)))


def shopping_list(item_tables: dict[str, pd.DataFrame], number_of_systems: int, cost_cap: float) -> pd.DataFrame:
    """The greedy ENMCS heuristic (Section 4.2.2): from no spares, buy one
    spare at a time of the item with the largest B_j / c_j, where B_j =
    sum over D of W_D x (ln Pr(NMCS_j <= D | s_j + 1) - ln Pr(NMCS_j <= D |
    s_j)) (4-19) and W_D = Pr(NMCS <= D) for the spares bought so far
    (4-20), recomputed after every buy. Of equal ratios, the first item.

    Takes per-item tables (`item_table`'s shape: `unit_cost`,
    `depot_stock_level`, `expected_backorders` and `confidence_0` ..
    `confidence_<number_of_systems>`, index the item's total stock), not
    the schema, so it runs on tables computed any other way. One row per
    step (index `step`, step 0 buying nothing): `item_purchased`,
    `marginal_value` (its B_j / c_j), `cumulative_cost`,
    `expected_backorders` (the items' sum at their splits),
    `availability` (1 - ENMCS / NAC, 4-2), `expected_systems_down`
    (ENMCS) and, per item, `stock_level_<item>` (its total) and
    `depot_stock_<item>` (of which at the depot).

    Stops after the step whose cost reaches `cost_cap`, or when every item
    has reached the last stock level of its table."""
    if cost_cap <= 0:
        raise ValueError("cost_cap must be positive")
    if not item_tables:
        raise ValueError("item_tables must not be empty")
    columns = confidence_columns(number_of_systems)
    names = list(item_tables)
    logs = [_log_confidences(table, columns) for table in item_tables.values()]
    ebos = [table["expected_backorders"].to_numpy(dtype=float) for table in item_tables.values()]
    costs = np.array([float(table["unit_cost"].iloc[0]) for table in item_tables.values()])
    tops = np.array([len(table) - 1 for table in item_tables.values()])

    stock = np.zeros(len(names), dtype=int)
    current = np.array([ebo[0] for ebo in ebos])
    # each item's logarithms at its current stock, summed afresh at every step: a running
    # sum would keep the rounding of its largest terms long after they are gone
    rows = np.array([log[0] for log in logs])
    summed = rows.sum(axis=0)
    with np.errstate(invalid="ignore"):
        gains = np.array([log[1] - log[0] if len(log) > 1 else np.zeros(len(columns)) for log in logs])

    bought, values = [-1], [math.nan]
    total_costs, totals, downs = [0.0], [float(np.sum(current))], [expected_systems_down(summed)]
    total_cost = 0.0
    while True:
        active = np.flatnonzero(stock < tops)
        if not len(active):
            break
        weights = np.exp(summed)
        used = weights > 0
        benefit = gains[np.ix_(active, used)] @ weights[used]
        quotients = benefit / costs[active]
        best = int(np.argmax(quotients))
        choice, value = int(active[best]), float(quotients[best])

        log = logs[choice]
        stock[choice] += 1
        rows[choice] = log[stock[choice]]
        summed = rows.sum(axis=0)
        current[choice] = ebos[choice][stock[choice]]
        if stock[choice] < tops[choice]:
            with np.errstate(invalid="ignore"):
                gains[choice] = log[stock[choice] + 1] - log[stock[choice]]
        total_cost += costs[choice]

        bought.append(choice)
        values.append(value)
        total_costs.append(total_cost)
        totals.append(float(np.sum(current)))
        downs.append(expected_systems_down(summed))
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
            "marginal_value": values,
            "cumulative_cost": total_costs,
            "expected_backorders": totals,
            "availability": 1 - down / number_of_systems,
            "expected_systems_down": down,
        },
        index=pd.RangeIndex(steps, name="step"),
    )
    depot = {name: table_["depot_stock_level"].to_numpy(dtype=int) for name, table_ in item_tables.items()}
    stocks = pd.DataFrame(
        {f"stock_level_{name}": stock_levels[:, j] for j, name in enumerate(names)}
        | {f"depot_stock_{name}": depot[name][stock_levels[:, j]] for j, name in enumerate(names)},
        index=table.index,
    )
    return pd.concat([table, stocks], axis=1)


def analytic_shopping_list(params: Params, *, raised_precision: bool = False) -> pd.DataFrame:
    """`shopping_list(item_tables(params), params.number_of_systems,
    params.cost_cap)`, at raised precision if asked; `ValueError` before
    anything is computed if the input cannot be (`check_computable`)."""
    check_computable(params)
    return shopping_list(
        item_tables(params, raised_precision=raised_precision), params.number_of_systems, params.cost_cap
    )


def table_rows(params: Params, *, raised_precision: bool = False) -> int:
    """The most rows `analytic_shopping_list` can have, known without
    computing it: Model 2's `table_rows`, as the list buys one spare per
    step under the same rule for stopping."""
    return _model_2_table_rows(params)


# In the unit of Model 1's `work`, measured on one machine: building a base
# table, a row of one (a Poisson row, a negative binomial row, a row in
# decimal), and each candidate split, confidence and logarithm of an item table
BASE_TABLE_WORK = 450.0
ROW_WORK = 2.0
DECIMAL_ROW_WORK = 8.0
SPLIT_WORK = 0.5
CONFIDENCE_WORK = 1.0
DECIMAL_LOG_WORK = 12.0
ITEM_WORK = 2000.0
# a step of the shopping list, and each item's benefit within it per D
STEP_WORK = 60.0
BENEFIT_WORK = 0.02
RUN_WORK = 2000.0


def _item_work(params: Params, item: LRUItem, *, raised_precision: bool) -> float:
    top = as_work(item.max_stock_level)
    in_decimal = raised_precision_needed(params, item, raised_precision=raised_precision)
    systems = as_work(params.number_of_systems)
    reach = systems * as_work(item.quantity_per_system)
    confidences = (top + 1) * (systems + 1)
    rows = (top + 1) * (top + 2) / 2 + (top + 1) * reach
    return (
        ITEM_WORK
        + (top + 1) * BASE_TABLE_WORK
        + rows * (DECIMAL_ROW_WORK if in_decimal else ROW_WORK)
        + (top + 1) * (top + 2) / 2 * SPLIT_WORK
        + confidences * (CONFIDENCE_WORK + (DECIMAL_LOG_WORK if in_decimal else 0.0))
    )


def work(params: Params, *, raised_precision: bool = False) -> float:
    """An upper bound, up to the constants measured for it, on the
    elementary steps `analytic_shopping_list(params,
    raised_precision=raised_precision)` takes, known without running it.
    Each item tabulates a base table for every depot stock 0..s^max, of
    s^max - s_0 + NAC x QPA + 1 rows, tries every split of every total, and
    holds NAC + 1 confidences per total; each step of the list forms every
    item's benefit over NAC + 1 values of D, for at most Model 2's
    `allocation_steps` steps."""
    items = sum(_item_work(params, item, raised_precision=raised_precision) for item in params.items)
    levels = [as_work(item.max_stock_level) for item in params.items]
    steps = min(
        allocation_steps([item.unit_cost for item in params.items], levels, params.cost_cap), sum(levels) + 1
    )
    per_step = STEP_WORK + BENEFIT_WORK * len(params.items) * (as_work(params.number_of_systems) + 1)
    return finite_or_inf(RUN_WORK + items + steps * per_step)


def precompute(raw: object, params: Params, *, raised_precision: bool = False) -> list[Check]:
    """How this input's table will be computed, as a record: each item's
    failure-rate path, its pipelines on the evaluation day and the
    arithmetic, then the approximation. `ValueError` if it cannot be
    computed at all (`check_computable`)."""
    check_computable(params)
    paths = [check for item in getattr(raw, "items", []) for check in item.path_checks()]
    return [
        *paths,
        *(check for item in params.items for check in _item_checks(params, item, raised_precision=raised_precision)),
        _approximation_check(params),
    ]


def _item_checks(params: Params, item: LRUItem, *, raised_precision: bool) -> list[Check]:
    day = params.evaluation_day
    means = pipeline_means(item, params.flying_program, day)
    pipelines = Check(
        "precompute",
        item.item_name,
        f"At the end of day {day} the item has on average {means['base_repair']:g} units in base repair, "
        f"{means['order_and_ship']:g} in order and ship, and {means['depot_repair']:g} in depot repair on day "
        f"{day - item.order_and_ship_time}, from the flying hours of the days each pipeline reaches back to.",
        "These are the means (and variances) its base and depot tables are computed from.",
        "info",
    )
    mean = math.fsum(means.values())
    in_decimal = (
        f"Its tables are computed in {DECIMAL_DIGITS}-digit decimal arithmetic; the expected backorders and "
        "the logarithms of its confidences are rounded to doubles for the shopping list."
    )
    if mean > RAISED_PRECISION_ABOVE:
        precision = Check(
            "precompute",
            item.item_name,
            f"The mean number of units in its pipeline with no stock at the depot is {mean:g}, above "
            f"{RAISED_PRECISION_ABOVE:g}. Its recursions start from exp(-{mean:g}) or a larger value: double "
            "precision cannot represent that beyond about 708, and below that its rounding residue grows with "
            "the mean.",
            in_decimal,
            "warning",
        )
    elif raised_precision:
        precision = Check("precompute", item.item_name, "Raised precision was requested.", in_decimal, "info")
    else:
        precision = Check(
            "precompute",
            item.item_name,
            f"The mean number of units in its pipeline with no stock at the depot is {mean:g}, at most "
            f"{RAISED_PRECISION_ABOVE:g}.",
            "Its tables are computed in double precision.",
            "info",
        )
    return [pipelines, precision]


def _approximation_check(params: Params) -> Check:
    if params.approximation == "metric":
        decision = "Every item's base pipeline is taken as Poisson (a constant variance-to-mean ratio of 1)."
    else:
        decision = (
            "An item's base pipeline is taken as negative binomial with its mean and variance when the depot "
            "holds stock, and as Poisson when it holds none (VARI-METRIC)."
        )
    return Check("precompute", "all items", f"The approximation is {params.approximation}.", decision, "info")


# a fall of availability at a step by at most this much is rounding, not the shopping list's choice
ROUNDING_FALL = 1e-12


def postcheck(params: Params, table: pd.DataFrame, *, raised_precision: bool = False) -> list[Check]:
    """What the computed table shows that its reader has to know:
    expected backorders below zero or going up, availability above 1 or
    falling by at most `ROUNDING_FALL` at a step (rounding residue),
    availability below 0 (the source's count of more than NAC systems
    down), and availability falling by more at a step (the shopping list's
    choice)."""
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
        if raised_precision or all(
            raised_precision_needed(params, item, raised_precision=raised_precision) for item in params.items
        ):
            decision = (
                f"These steps lie below what the item tables resolve even in {DECIMAL_DIGITS}-digit arithmetic, "
                "or below a double's resolution of availability near 1; read them as no backorders and full "
                "availability, or lower cost_cap."
            )
            checks += [Check("postcheck", "all items", finding, decision, "warning") for finding in findings]
        else:
            decision = (
                "This is rounding residue of double-precision arithmetic where the true value is close to its "
                f"bound. Computing this model at raised precision ({DECIMAL_DIGITS} digits) removes it."
            )
            checks += [Check("postcheck", "all items", finding, decision, "warning", True) for finding in findings]
    below = table["availability"] < 0
    if below.any():
        checks.append(
            Check(
                "postcheck",
                "all items",
                f"availability is below 0 in {int(below.sum())} of {len(table)} rows, the first at step "
                f"{below.idxmax()}: there the items' backorders are likely to hold down more than all "
                f"{params.number_of_systems} systems.",
                "The source's expected number of systems down sums Pr(NMCS > D) up to D = NAC, so it counts "
                "the probability of more than NAC systems down that its backorder distributions give; read "
                "these rows as no system available.",
                "warning",
            )
        )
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
    return checks or [Check("postcheck", "all items", "Every value is within its valid range.", "", "info")]


def basket_for_availability_targets(
    table: pd.DataFrame,
    number_of_systems: int,
    availability_targets: list[float],
) -> pd.DataFrame:
    """For each of several availability targets (e.g. [0.8, 0.9, 0.95]),
    the first (cheapest) step whose `availability` (1 - ENMCS / NAC under
    cannibalization) reaches it, one row per target. `number_of_systems`
    is only checked: the table's availability already counts it."""
    if number_of_systems <= 0:
        raise ValueError("number_of_systems must be positive")
    if not availability_targets:
        raise ValueError("provide at least one availability target")
    records = []
    for target in availability_targets:
        if not 0 < target < 1:
            raise ValueError(f"availability target {target!r} must be in (0, 1)")
        reached = table[table["availability"] >= target]
        if reached.empty:
            raise ValueError("no step in the tabulated range satisfies the target(s)")
        row = reached.iloc[0]
        record = row.to_dict()
        record["availability_target"] = target
        record["achieved_availability"] = row["availability"]
        record["step"] = int(row.name)
        records.append(record)
    return pd.DataFrame.from_records(records).set_index("availability_target")
