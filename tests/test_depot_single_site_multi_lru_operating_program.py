import itertools
import math
from decimal import Context, Decimal, Inexact, localcontext
from functools import partial

import numpy as np
import pandas as pd
import pytest
from e2e_helpers import write_end_to_end_outputs
from pydantic import ValidationError

from logistics_optim.checks import checks_frame
from logistics_optim.models.depot_multi_site_single_lru.compute import (
    VARIANCE_TOLERANCE,
)
from logistics_optim.models.depot_single_site_multi_lru_operating_program import (
    EXAMPLE,
    DepotSingleSiteMultiLRUOperatingProgramInput,
    DepotSingleSiteMultiLRUOperatingProgramRawInput,
    ItemRawInput,
    LRUItem,
    OperatingPeriod,
    OperatingPeriodRawInput,
    ProgramHours,
    analytic_shopping_list,
    basket_for_availability_targets,
    check_computable,
    compute,
    depot_table,
    item_table,
    item_tables,
    log_confidence_columns,
    operating_hours,
    pipeline_means,
    postcheck,
    precompute,
    raised_precision_needed,
    resolve,
    shopping_list,
    table_rows,
    work,
)
from logistics_optim.models.depot_single_site_multi_lru_operating_program import (
    checks as model_9_checks,
)
from logistics_optim.models.depot_single_site_multi_lru_operating_program import (
    tables as model_9_tables,
)
from logistics_optim.models.depot_single_site_multi_lru_operating_program.plots import (
    plot_availability_curve,
    plot_efficient_curve,
    plot_stock_levels_by_item,
)
from logistics_optim.models.single_site_single_lru import (
    SingleSiteSingleLRUInput,
    backorder_table,
)
from logistics_optim.precision import decimal_context
from logistics_optim.registry import get_model
from logistics_optim.tabular import TabularInputError

NAME = "depot_single_site_multi_lru_operating_program"


def poisson_pmf(mean: float, k: int) -> float:
    return math.exp(k * math.log(mean) - mean - math.lgamma(k + 1)) if mean > 0 else float(k == 0)


def negative_binomial_pmf(mean: float, ratio: float, k: int) -> float:
    """Failures before r = mean / (ratio - 1) successes of probability 1 /
    ratio: mean `mean`, variance `ratio * mean`."""
    r = mean / (ratio - 1)
    return math.exp(
        math.lgamma(k + r) - math.lgamma(r) - math.lgamma(k + 1) - r * math.log(ratio) + k * math.log1p(-1 / ratio)
    )


ONE_PROGRAM = [
    OperatingPeriod(from_day=0, operating_hours_per_day=80.0),
    OperatingPeriod(from_day=1, operating_hours_per_day=500.0),
    OperatingPeriod(from_day=5, operating_hours_per_day=300.0),
]
ONE_ITEM = LRUItem(
    item_name="lru",
    unit_price=1.0,
    removals_per_operating_hour=0.012,
    depot_repair_share=0.4,
    site_repair_turnaround_time=4,
    order_and_shipping_time=2,
    depot_repair_and_transit_time=8,
    max_stock_level=40,
)


def one(approximation: str = "vari-metric") -> DepotSingleSiteMultiLRUOperatingProgramInput:
    return DepotSingleSiteMultiLRUOperatingProgramInput(
        items=[ONE_ITEM],
        operating_program=ONE_PROGRAM,
        evaluation_day=5,
        number_of_systems=10,
        cost_cap=40.0,
        approximation=approximation,
    )


def means_of(item: LRUItem, params: DepotSingleSiteMultiLRUOperatingProgramInput, day: int | None = None) -> dict:
    day = params.evaluation_day if day is None else day
    return pipeline_means(item, ProgramHours(params.operating_program), day)


def small(approximation: str = "vari-metric", number_of_systems: int = 3) -> DepotSingleSiteMultiLRUOperatingProgramInput:
    return DepotSingleSiteMultiLRUOperatingProgramInput(
        items=[
            LRUItem(
                item_name="a",
                unit_price=2.0,
                removals_per_operating_hour=0.02,
                depot_repair_share=0.6,
                site_repair_turnaround_time=2,
                order_and_shipping_time=2,
                depot_repair_and_transit_time=6,
                max_stock_level=9,
            ),
            LRUItem(
                item_name="b",
                unit_price=1.0,
                removals_per_operating_hour=0.01,
                quantity_per_system=2,
                depot_repair_share=0.3,
                site_repair_turnaround_time=3,
                order_and_shipping_time=1,
                depot_repair_and_transit_time=4,
                max_stock_level=8,
            ),
        ],
        operating_program=[
            OperatingPeriod(from_day=0, operating_hours_per_day=20.0),
            OperatingPeriod(from_day=2, operating_hours_per_day=90.0),
            OperatingPeriod(from_day=5, operating_hours_per_day=50.0),
        ],
        evaluation_day=6,
        number_of_systems=number_of_systems,
        cost_cap=100.0,
        approximation=approximation,
    )


def direct_depot_moments(mean: float, depot_stock: int, terms: int = 300) -> tuple[float, float]:
    """Mean and variance of the depot's backorders, summed term by term from
    their distribution: a spike at zero and the tail of the Poisson depot
    repair pipeline beyond the depot stock (3-5)-(3-9)."""
    tail = [(k, poisson_pmf(mean, depot_stock + k)) for k in range(1, terms)]
    first = sum(k * p for k, p in tail)
    second = sum(k * k * p for k, p in tail)
    return first, second - first**2


def direct_pmf(params, item, depot_stock: int):
    """The site's pipeline distribution at this depot stock, from the
    pipelines' means summed day by day and the depot moments summed term by
    term (3-10, 3-11, 3-15)."""
    means = means_of(item, params)
    depot_mean, depot_variance = direct_depot_moments(means["depot_repair"], depot_stock)
    mean = means["site_repair"] + means["order_and_shipping"] + depot_mean
    variance = means["site_repair"] + means["order_and_shipping"] + depot_variance
    if params.approximation == "metric" or depot_stock == 0 or variance <= mean:
        return lambda k: poisson_pmf(mean, k)
    return lambda k: negative_binomial_pmf(mean, variance / mean, k)


def direct_ebo(pmf, stock: int, terms: int = 300) -> float:
    return sum((k - stock) * pmf(k) for k in range(stock + 1, stock + terms))


def direct_cdf(pmf, upto: int) -> float:
    return sum(pmf(k) for k in range(upto + 1))


# --- the pipelines against Hillestad and Carrillo's closed forms ---


def integrated_demand(program: list[OperatingPeriod], rate_per_hour: float, start: float, end: float, steps: int = 400) -> float:
    """The integral of the demand intensity over (start, end], the intensity
    on day k being the rate times the day's operating hours on (k - 1, k], by
    a midpoint sum."""
    days = {period.from_day: period.operating_hours_per_day for period in program}

    def intensity(t: float) -> float:
        day = math.ceil(t)
        hours = days[max(d for d in days if d <= max(day, 0))]
        return rate_per_hour * hours

    width = (end - start) / (steps * max(end - start, 1))
    count = round((end - start) / width) if end > start else 0
    return sum(intensity(start + (i + 0.5) * width) for i in range(count)) * width


@pytest.mark.parametrize("day", [0, 1, 3, 6, 9, 30])
def test_pipeline_means_are_the_integral_of_the_intensity_over_the_service_time(day):
    """Hillestad and Carrillo 1980 (pp. 7-8): with ample repair
    capacity the number in a service of fixed length d started by a
    nonhomogeneous Poisson process is Poisson with mean the integral of the
    intensity over the last d (Appendix A, cases B and E)."""
    item = small().items[0]
    program = small().operating_program
    rate = item.removals_per_operating_hour * item.quantity_per_system
    means = pipeline_means(item, ProgramHours(program), day)
    ost, drt = item.order_and_shipping_time, item.depot_repair_and_transit_time

    assert means["site_repair"] == pytest.approx(
        (1 - item.depot_repair_share) * integrated_demand(program, rate, day - item.site_repair_turnaround_time, day), rel=1e-9
    )
    assert means["order_and_shipping"] == pytest.approx(item.depot_repair_share * integrated_demand(program, rate, day - ost, day), rel=1e-9)
    assert means["depot_repair"] == pytest.approx(
        item.depot_repair_share * integrated_demand(program, rate, day - ost - drt, day - ost), rel=1e-9
    )


@pytest.mark.parametrize("day", range(14))
def test_demand_starting_on_day_1_fills_a_fixed_service_linearly(day):
    """Hillestad and Carrillo 1980, Appendix A: no demand before
    time 0 and constant demand m after it fill a service of fixed length d
    to m * min(t, d)."""
    item = ONE_ITEM
    program = [OperatingPeriod(from_day=0, operating_hours_per_day=0.0), OperatingPeriod(from_day=1, operating_hours_per_day=300.0)]
    m = item.removals_per_operating_hour * 300.0
    to_depot, ost = item.depot_repair_share, item.order_and_shipping_time

    means = pipeline_means(item, ProgramHours(program), day)

    assert means["site_repair"] == pytest.approx(m * (1 - to_depot) * min(day, item.site_repair_turnaround_time))
    assert means["order_and_shipping"] == pytest.approx(m * to_depot * min(day, ost))
    assert means["depot_repair"] == pytest.approx(m * to_depot * min(max(day - ost, 0), item.depot_repair_and_transit_time))


def test_operating_hours_add_up_days_before_0_at_the_day_0_rate():
    assert operating_hours(ONE_PROGRAM, -6, 3) == 7 * 80 + 3 * 500
    assert operating_hours(ONE_PROGRAM, 4, 20) == 500 + 16 * 300
    assert operating_hours(ONE_PROGRAM, 5, 4) == 0


def test_program_hours_are_the_day_by_day_sum_rounded_once():
    rates = [0.1, 1e-300, 7.3, 1e300, 0.0, 2.5]
    program = [OperatingPeriod(from_day=3 * i, operating_hours_per_day=rate) for i, rate in enumerate(rates)]
    hours = ProgramHours(program)

    def by_day(day: int) -> float:
        return rates[min(max(day, 0) // 3, len(rates) - 1)]

    for first, last in [(-4, 2), (1, 7), (2, 8), (5, 10), (9, 30), (12, 20), (-3, -1)]:
        assert hours(first, last) == math.fsum(by_day(day) for day in range(first, last + 1))
    assert ProgramHours([OperatingPeriod(from_day=0, operating_hours_per_day=1.7e308)])(1, 2) == math.inf


# --- depot, split and confidences against direct sums ---


@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_item_tables_match_direct_sums(approximation):
    params = small(approximation)
    for item in params.items:
        table = item_table(params, item)
        means = means_of(item, params)
        for total in range(item.max_stock_level + 1):
            ebos = {s0: direct_ebo(direct_pmf(params, item, s0), total - s0) for s0 in range(total + 1)}
            best = min(ebos, key=ebos.get)
            row = table.loc[total]
            depot_mean, depot_variance = direct_depot_moments(means["depot_repair"], int(row["depot_stock_level"]))

            assert ebos[int(row["depot_stock_level"])] == pytest.approx(ebos[best], abs=1e-12)
            assert row["site_stock_level"] == total - row["depot_stock_level"]
            assert row["expected_backorders"] == pytest.approx(ebos[best], abs=1e-12)
            assert row[["depot_expected_backorders", "depot_backorder_variance"]].tolist() == pytest.approx(
                [depot_mean, depot_variance], abs=1e-12
            )
            local = means["site_repair"] + means["order_and_shipping"]
            assert row["pipeline_mean"] == pytest.approx(local + depot_mean, abs=1e-12)
            pmf = direct_pmf(params, item, int(row["depot_stock_level"]))
            for d in range(params.number_of_systems + 1):
                upto = int(row["site_stock_level"]) + d * item.quantity_per_system
                cdf = direct_cdf(pmf, upto)
                assert row[f"log_confidence_{d}"] == pytest.approx(math.log(cdf) if cdf > 0 else -math.inf, abs=1e-12)


def test_the_split_moves_spares_to_the_depot_where_that_lowers_site_backorders():
    table = item_table(one(), ONE_ITEM)

    assert table["depot_stock_level"].max() > 0
    assert (table["expected_backorders"].diff().dropna() <= 0).all()


def test_with_nothing_sent_to_the_depot_no_spare_is_held_there():
    item = ONE_ITEM.model_copy(update={"depot_repair_share": 0.0})
    params = one().model_copy(update={"items": [item]})
    table = item_table(params, item)

    assert (table["depot_stock_level"] == 0).all()
    assert table.loc[0, "expected_backorders"] == pytest.approx(means_of(item, params)["site_repair"])


def test_an_item_with_no_demand_in_its_pipelines_has_none_backordered():
    program = [OperatingPeriod(from_day=0, operating_hours_per_day=0.0), OperatingPeriod(from_day=20, operating_hours_per_day=50.0)]
    params = one().model_copy(update={"operating_program": program})
    table = item_table(params, ONE_ITEM)

    assert (table["expected_backorders"] == 0).all()
    assert (table.filter(like="log_confidence_") == 0).all().all()


# --- availability with cannibalization ---


def test_expected_systems_down_is_the_expected_most_systems_down_for_any_item():
    """Slay et al. 1996, Section 4.1, eqs. 4-1 to 4-8, and Section 4.2.2, eq. 4-13: with
    cannibalization the systems down are the most any item holds down,
    ceil(BO_l / QPA_l), and the expected number counts up to NAC + 1. Here
    by enumerating both items' backorders."""
    params = small(number_of_systems=4)
    tables = item_tables(params)
    table = shopping_list(tables, params.number_of_systems, params.cost_cap)
    for step in (0, 3, 7, 12):
        row = table.loc[step]
        pmfs = []
        for item in params.items:
            total = int(row[f"stock_level_{item.item_name}"])
            depot = int(tables[item.item_name].loc[total, "depot_stock_level"])
            pmf = direct_pmf(params, item, depot)
            site = total - depot
            backorders = [direct_cdf(pmf, site)] + [pmf(site + k) for k in range(1, 60)]
            pmfs.append((item.quantity_per_system, backorders))
        expected = sum(
            p1 * p2 * min(max(math.ceil(b1 / q1), math.ceil(b2 / q2)), params.number_of_systems + 1)
            for (q1, bo1), (q2, bo2) in [tuple(pmfs)]
            for (b1, p1), (b2, p2) in itertools.product(enumerate(bo1), enumerate(bo2))
        )

        assert row["expected_systems_down"] == pytest.approx(expected, abs=1e-10)
        assert row["availability"] == pytest.approx(1 - expected / params.number_of_systems, abs=1e-12)


def log_confidence(table: pd.DataFrame, stock: int, d: int) -> float:
    return table.loc[stock, f"log_confidence_{d}"]


def test_each_step_buys_the_spare_with_the_largest_greedy_benefit_per_cost():
    """Slay et al. 1996, Section 4.2.2, eqs. 4-19 and 4-20: B_j = sum over D of
    Pr(NMCS <= D) x the change in ln Pr(NMCS_j <= D), divided by the unit
    price, here with explicit loops over the item tables."""
    params = small()
    tables = item_tables(params)
    table = shopping_list(tables, params.number_of_systems, params.cost_cap)

    assert_every_step_is_the_greedy_one(params, tables, table)


def assert_every_step_is_the_greedy_one(params, tables: dict[str, pd.DataFrame], table: pd.DataFrame) -> None:
    names = list(tables)
    for step in range(1, len(table)):
        before = {name: int(table.loc[step - 1, f"stock_level_{name}"]) for name in names}
        weights = [
            math.exp(sum(log_confidence(tables[name], before[name], d) for name in names))
            for d in range(params.number_of_systems + 1)
        ]
        ratios = {
            name: sum(
                w * (log_confidence(tables[name], before[name] + 1, d) - log_confidence(tables[name], before[name], d))
                for d, w in enumerate(weights)
            )
            / tables[name]["unit_price"].iloc[0]
            for name in names
            if before[name] < len(tables[name]) - 1
        }
        bought = table.loc[step, "item_purchased"]

        assert ratios[bought] == pytest.approx(max(ratios.values()), rel=1e-9, abs=1e-15)
        assert table.loc[step, "marginal_value"] == pytest.approx(ratios[bought], rel=1e-9, abs=1e-15)
        assert table.loc[step, "scaled_marginal_value"] == pytest.approx(ratios[bought] / max(weights), rel=1e-9)
        after = {name: int(table.loc[step, f"stock_level_{name}"]) for name in names}
        assert after == before | {bought: before[bought] + 1}
        assert table.loc[step, "expected_backorders"] == pytest.approx(
            sum(tables[name].loc[after[name], "expected_backorders"] for name in names), abs=1e-12
        )
        for name in names:
            assert table.loc[step, f"stock_level_{name}_depot"] == tables[name].loc[after[name], "depot_stock_level"]


def explicit_greedy(tables: dict[str, pd.DataFrame], number_of_systems: int, steps: int) -> list[str]:
    """Eqs. 4-19 and 4-20 by explicit loops, the weights of a step all
    divided by its largest, in logarithms, so that none underflows."""
    names = list(tables)
    stock = dict.fromkeys(names, 0)
    bought = []
    for _ in range(steps):
        logs = [
            sum(log_confidence(tables[name], stock[name], d) for name in names) for d in range(number_of_systems + 1)
        ]
        weights = [math.exp(log - max(logs)) for log in logs]
        ratios = {
            name: sum(
                w * (log_confidence(tables[name], stock[name] + 1, d) - log_confidence(tables[name], stock[name], d))
                for d, w in enumerate(weights)
                if w > 0
            )
            / tables[name]["unit_price"].iloc[0]
            for name in names
            if stock[name] < len(tables[name]) - 1
        }
        best = max(ratios, key=ratios.get)
        stock[best] += 1
        bought.append(best)
    return bought


def far_beyond_the_fleet() -> DepotSingleSiteMultiLRUOperatingProgramInput:
    """An expensive item with a short pipeline listed before 40 cheap items
    whose pipelines each hold down more than the fleet: with no spares the
    probability of at most 4 systems down is below the smallest double."""
    pipeline = {"depot_repair_share": 0.3, "site_repair_turnaround_time": 4, "order_and_shipping_time": 2, "depot_repair_and_transit_time": 9}
    items = [
        LRUItem(item_name="expensive", unit_price=500.0, removals_per_operating_hour=0.0004, max_stock_level=15, **pipeline)
    ]
    items += [
        LRUItem(item_name=f"cheap{i}", unit_price=10.0 + i, removals_per_operating_hour=0.012, max_stock_level=60, **pipeline)
        for i in range(40)
    ]
    return DepotSingleSiteMultiLRUOperatingProgramInput(
        items=items,
        operating_program=[
            OperatingPeriod(from_day=0, operating_hours_per_day=90.0),
            OperatingPeriod(from_day=1, operating_hours_per_day=550.0),
        ],
        evaluation_day=7,
        number_of_systems=4,
        cost_cap=1e9,
    )


def largest_log_weight(tables: dict[str, pd.DataFrame], number_of_systems: int) -> float:
    """ln Pr(NMCS <= NAC) with no spares, summed in logarithms."""
    return sum(log_confidence(table, 0, number_of_systems) for table in tables.values())


def test_weights_below_the_smallest_double_rank_the_items_as_the_source_does():
    params = far_beyond_the_fleet()
    tables = item_tables(params)
    table = shopping_list(tables, params.number_of_systems, params.cost_cap)
    checks = postcheck(params, table)

    assert largest_log_weight(tables, params.number_of_systems) < math.log(5e-324)

    assert table["item_purchased"].iloc[1:61].tolist() == explicit_greedy(tables, params.number_of_systems, 60)
    assert "expensive" not in table["item_purchased"].iloc[1:21].tolist()
    assert table.loc[1, "marginal_value"] == 0 and table.loc[1, "scaled_marginal_value"] > 0
    (underflow,) = [check for check in checks if check.finding.startswith("marginal_value is smaller")]
    assert underflow.level == "info" and "step 1" in underflow.finding
    assert not [check for check in checks if check.finding.startswith("No item's benefit")]


def test_marginal_value_is_formed_in_logarithms_and_exponentiated_last():
    """A tiny unit price makes B_j / c_j representable although the weights'
    common factor exp(ln Pr(NMCS <= NAC)) alone is not."""
    params = far_beyond_the_fleet()
    cheap = [item.model_copy(update={"unit_price": item.unit_price * 1e-300}) for item in params.items]
    tables = item_tables(params.model_copy(update={"items": cheap}))
    table = shopping_list(tables, params.number_of_systems, params.cost_cap)
    largest = largest_log_weight(tables, params.number_of_systems)

    assert math.exp(largest) == 0
    assert table.loc[1, "marginal_value"] > 0
    assert math.log(table.loc[1, "marginal_value"]) == pytest.approx(
        math.log(table.loc[1, "scaled_marginal_value"]) + largest, rel=1e-12
    )
    assert not [check for check in postcheck(params, table) if check.finding.startswith("marginal_value is smaller")]


def with_log_confidences(table: pd.DataFrame, log_value: float) -> pd.DataFrame:
    return table.assign(**dict.fromkeys(table.filter(like="log_confidence_").columns, log_value))


def test_at_raised_precision_the_logarithms_are_decimals():
    params = small()
    item = params.items[0]
    columns = log_confidence_columns(params.number_of_systems)
    raised = item_table(params, item, raised_precision=True)[columns].to_numpy()

    assert all(isinstance(value, Decimal) for value in raised.flat)
    assert raised.astype(float) == pytest.approx(item_table(params, item)[columns].to_numpy(), abs=1e-12)


def test_the_change_between_two_decimal_logarithms_is_formed_before_it_is_rounded():
    """Two logarithms that round to the same double still differ by 1e-20:
    the benefit of the spare between them is positive."""
    params = small()
    tables = item_tables(params, raised_precision=True)
    columns = log_confidence_columns(params.number_of_systems)
    close = tables["a"].iloc[:2].copy()
    close[columns] = [[Decimal(-1000) - Decimal("1e-20")] * len(columns), [Decimal(-1000)] * len(columns)]
    full = tables["b"].copy()
    full[columns] = [[Decimal(0)] * len(columns)] * len(full)
    rounded = {"a": close.astype(dict.fromkeys(columns, float)), "b": full}

    assert float(close.iloc[0][columns[0]]) == float(close.iloc[1][columns[0]])
    # every weight 1, a's change 1e-20 at each of the 4 values of D, at a unit price of 2
    assert shopping_list({"a": close, "b": full}, 3, params.cost_cap).loc[1, "scaled_marginal_value"] == pytest.approx(
        4e-20 / 2, rel=1e-12, abs=0
    )
    assert shopping_list(rounded, 3, params.cost_cap).loc[1, "scaled_marginal_value"] == 0


def one_item_table(log_rows: list[list], unit_price: float = 1.0) -> dict[str, pd.DataFrame]:
    """A table in `item_table`'s shape holding only what `shopping_list`
    reads, with these logarithms of confidences per row."""
    columns = log_confidence_columns(len(log_rows[0]) - 1)
    table = pd.DataFrame(log_rows, columns=columns, index=pd.RangeIndex(len(log_rows), name="stock_level"))
    return {"a": table.assign(unit_price=unit_price, depot_stock_level=0, expected_backorders=0.0)}


def test_at_raised_precision_the_logarithms_stay_decimal_up_to_each_exp():
    """ln Pr(NMCS <= 0) is 1 below ln Pr(NMCS <= 1), both near -1e20, where
    a double resolves nothing finer than 16,384: the weights are e^-1 and 1
    only if their difference is formed before it is rounded (rounded first,
    both are 1 and the benefit 1). A double in a decimal table converts
    exactly (the second column)."""
    huge = Decimal(-(10**20))
    tables = one_item_table([[huge - 1, -1e20], [huge, -1e20]])

    assert tables["a"]["log_confidence_1"].dtype == float
    assert shopping_list(tables, 1, 10.0).loc[1, "scaled_marginal_value"] == pytest.approx(math.exp(-1), rel=1e-14)


def test_marginal_value_is_formed_in_logarithms_where_the_ranked_ratio_is_beyond_a_double():
    """B_j / c_j = 2 e^-100 / 1e-310 is a double although the scaled ratio
    2 / 1e-310, times the normal double e^-100, is not."""
    params = small().model_copy(update={"items": small().items[:1]})
    tables = one_item_table([[-100.0, -100.0], [-99.0, -99.0]], unit_price=1e-310)
    table = shopping_list(tables, 1, 1.0)

    assert table.loc[1, "scaled_marginal_value"] == math.inf
    assert table.loc[1, "marginal_value"] == pytest.approx(2 * math.exp(-100) / 1e-310, rel=1e-12)
    (overflow,) = [check for check in postcheck(params, table) if check.finding.startswith("The best benefit")]
    assert overflow.level == "warning" and "step 1" in overflow.finding and "larger unit" in overflow.decision


def test_a_ratio_of_minus_infinity_is_not_reported_as_beyond_a_double():
    # the next spare's split drops a confidence to 0: a benefit of minus infinity, not a tiny cost
    table = shopping_list(one_item_table([[-1.0, -0.5], [-math.inf, -math.inf], [-0.5, -0.2]]), 1, 10.0)

    assert table.loc[1, "scaled_marginal_value"] == -math.inf
    params = small().model_copy(update={"items": small().items[:1]})
    assert not [check for check in postcheck(params, table) if check.finding.startswith("The best benefit")]


def test_marginal_value_at_raised_precision_is_its_decimal_logarithm_exponentiated_once():
    """2 exp(L) with L = -700.123456789012345678901234567: rounding L to a
    double first would be about 9e-14 off."""
    log_largest = Decimal("-700.123456789012345678901234567")
    tables = one_item_table([[log_largest] * 2, [log_largest + 1] * 2])
    with localcontext(decimal_context()):
        expected = float(2 * log_largest.exp())

    assert shopping_list(tables, 1, 10.0).loc[1, "marginal_value"] == pytest.approx(expected, rel=1e-15, abs=0)


def test_the_shopping_list_does_not_depend_on_the_callers_decimal_context():
    params = small()
    tables = item_tables(params, raised_precision=True)
    tables["a"] = tables["a"].assign(unit_price=3.7)
    expected = shopping_list(tables, params.number_of_systems, params.cost_cap)
    with localcontext(Context(prec=3, traps=[Inexact])):
        table = shopping_list(tables, params.number_of_systems, params.cost_cap)

    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize("raised_precision", [False, True])
def test_a_marginal_value_beyond_a_double_is_infinite(raised_precision):
    log_rows = [[-1.0, -1.0], [0.0, 0.0]]
    if raised_precision:
        log_rows = [[Decimal(value) for value in row] for row in log_rows]
    table = shopping_list(one_item_table(log_rows, unit_price=5e-324), 1, 1.0)

    assert table.loc[1, ["marginal_value", "scaled_marginal_value"]].tolist() == [math.inf, math.inf]


def test_steps_where_no_benefit_is_positive_are_recorded():
    params = small()
    tables = item_tables(params)
    # every confidence already 1: availability is 1 and no spare changes anything
    full = shopping_list({name: with_log_confidences(table, 0.0) for name, table in tables.items()}, 3, params.cost_cap)
    # item a, bought out at no stock, holds systems down that b's spares cannot raise
    held = {"a": with_log_confidences(tables["a"].iloc[:1], math.log(0.5)), "b": with_log_confidences(tables["b"], 0.0)}
    stuck = shopping_list(held, 3, params.cost_cap)

    assert (full["scaled_marginal_value"].iloc[1:] == 0).all()
    assert full.loc[1, "item_purchased"] == "a"
    (record,) = [check for check in postcheck(params, full) if check.finding.startswith("No item's benefit")]
    assert record.level == "info" and "within 1e-12 of 1" in record.finding
    assert (stuck["availability"] < 1).all() and (stuck["item_purchased"].iloc[1:] == "b").all()
    (warning,) = [check for check in postcheck(params, stuck) if check.finding.startswith("No item's benefit")]
    assert warning.level == "warning" and warning.suggests_raised_precision
    assert f"at {len(stuck) - 1} of {len(stuck) - 1} steps where availability is below 1" in warning.finding


def two_items_to_full_availability(
    hold: bool = False, operating_hours_per_day: float = 10.0, max_stock_levels: tuple[int, int] = (30, 25)
) -> DepotSingleSiteMultiLRUOperatingProgramInput:
    """Two items alike but for their price, with stock far beyond what 50
    digits tell apart; with `hold`, a third one whose single spare leaves
    availability near 0.61."""
    times = {"depot_repair_share": 0.5, "site_repair_turnaround_time": 2, "order_and_shipping_time": 4, "depot_repair_and_transit_time": 10}
    top_a, top_b = max_stock_levels
    items = [
        LRUItem(item_name="a", unit_price=1.0, removals_per_operating_hour=0.001, max_stock_level=top_a, **times),
        LRUItem(item_name="b", unit_price=2.0, removals_per_operating_hour=0.001, max_stock_level=top_b, **times),
    ]
    if hold:
        items.append(LRUItem(item_name="hold", unit_price=1.0, removals_per_operating_hour=0.02, max_stock_level=1, **times))
    return DepotSingleSiteMultiLRUOperatingProgramInput(
        items=items,
        operating_program=[OperatingPeriod(from_day=0, operating_hours_per_day=operating_hours_per_day)],
        evaluation_day=5,
        number_of_systems=2,
        cost_cap=1e9,
    )


def unresolved_checks(params, table: pd.DataFrame, raised_precision: bool = True) -> list:
    checks = postcheck(params, table, raised_precision=raised_precision)
    return [check for check in checks if "too small for 50-digit arithmetic" in check.finding]


def unresolved_steps(params, table: pd.DataFrame) -> list[int]:
    """The steps postcheck records, found by giving it one step at a time."""
    return [step for step in table.index[1:] if unresolved_checks(params, table.loc[step - 1 : step])]


@pytest.mark.parametrize(
    ("hold", "step", "level", "where"),
    [(False, 48, "info", "within 1e-12 of 1"), (True, 49, "warning", "where availability is below 1")],
)
def test_steps_whose_benefit_50_digits_do_not_resolve_are_recorded(hold, step, level, where):
    params = two_items_to_full_availability(hold)
    doubles = analytic_shopping_list(params)
    decimals = analytic_shopping_list(params, raised_precision=True)
    steps = unresolved_steps(params, decimals)
    checks = postcheck(params, decimals, raised_precision=True)

    assert (decimals.loc[step, "item_purchased"], doubles.loc[step, "item_purchased"]) == ("a", "b")
    assert decimals.loc[step, "scaled_marginal_value"] > 0 and step in steps
    (record,) = unresolved_checks(params, decimals)
    assert record.level == level and where in record.finding and not record.suggests_raised_precision
    assert f"at {len(steps)} of {len(decimals) - 1} steps" in record.finding
    assert record.finding.endswith(f"the first at step {steps[0]}.")
    assert ("for more than it needs" in record.decision) == (level == "warning")
    assert "without raised precision" in record.decision
    if level == "warning":
        assert not [check for check in checks if "within its valid range" in check.finding]
    assert (decimals.loc[steps, "scaled_marginal_value"] > 0).all()
    assert not unresolved_checks(params, doubles, raised_precision=False)


def hand_made_list(benefits: list[float], stock_a: list[int], availability: list[float]) -> pd.DataFrame:
    """A list for `two_items_to_full_availability()` with these best ratios
    at steps 1, 2, ..., a's stock and availability at steps 0, 1, ..."""
    steps = range(len(stock_a))
    return pd.DataFrame(
        {
            "marginal_value": [math.nan, *benefits],
            "scaled_marginal_value": [math.nan, *benefits],
            "expected_backorders": 0.0,
            "availability": availability,
            "stock_level_a": stock_a,
            "stock_level_b": [step - (stock - stock_a[0]) for step, stock in zip(steps, stock_a)],
            "stock_level_a_depot": 0,
            "stock_level_b_depot": 0,
        },
        index=pd.RangeIndex(len(stock_a), name="step"),
    )


def test_a_resolved_benefit_is_recorded_while_a_cheaper_item_can_outrank_it():
    """The limit on a benefit is 10 x 32^3 x 1e-50 x 3 = 9.8e-45. An item
    b, at a cost of 2, with a benefit of 1.2e-44 is above it, but its ratio
    of 6e-45 is within what the limit makes of a, at a cost of 1."""
    params = two_items_to_full_availability()

    assert unresolved_checks(params, hand_made_list([6e-45], [29, 29], [0.5, 0.5]))
    # a bought out: only b is left to buy
    assert not unresolved_checks(params, hand_made_list([6e-45], [30, 30], [0.5, 0.5]))
    assert unresolved_checks(params, hand_made_list([4.5e-45], [30, 30], [0.5, 0.5]))


def test_unresolved_steps_below_full_availability_and_at_it_are_counted_apart():
    params = two_items_to_full_availability()
    benefits = [1e-10, 1e-48, 0.0, math.inf, 1e-48, 1e-48, -1e-48]
    table = hand_made_list(benefits, [0] * 8, [0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0])

    warning, info = unresolved_checks(params, table)
    assert (warning.level, info.level) == ("warning", "info")
    assert "at 2 of 7 steps where availability is below 1, the first at step 2." in warning.finding
    assert "at 1 of 7 steps" in info.finding and info.finding.endswith("the first at step 6.")


def test_a_large_pipeline_with_little_stock_has_no_unresolved_steps():
    params = two_items_to_full_availability(operating_hours_per_day=1e6, max_stock_levels=(6, 5))
    table = analytic_shopping_list(params, raised_precision=True)

    assert len(table) == 12 and not unresolved_checks(params, table)


def random_input(rng: np.random.Generator) -> DepotSingleSiteMultiLRUOperatingProgramInput:
    return DepotSingleSiteMultiLRUOperatingProgramInput(
        items=[
            LRUItem(
                item_name=name,
                unit_price=float(rng.choice([1.0, 3.0, 20.0, 400.0])),
                removals_per_operating_hour=float(rng.uniform(0.0005, 0.01)),
                quantity_per_system=int(rng.integers(1, 3)),
                depot_repair_share=float(rng.uniform(0, 1)),
                site_repair_turnaround_time=int(rng.integers(1, 5)),
                order_and_shipping_time=int(rng.integers(1, 5)),
                depot_repair_and_transit_time=int(rng.integers(1, 12)),
                max_stock_level=int(rng.integers(20, 41)),
            )
            for name in "abc"
        ],
        operating_program=[OperatingPeriod(from_day=0, operating_hours_per_day=20.0)],
        evaluation_day=5,
        number_of_systems=2,
        cost_cap=1e9,
    )


def wrongly_bought(params, table: pd.DataFrame, exact: dict[str, pd.DataFrame]) -> list[int]:
    """The steps with a positive best benefit whose item has, at the stock
    before the step, a lower benefit per cost by the `exact` tables than
    another item that can still be bought."""
    columns = log_confidence_columns(params.number_of_systems)
    logs = {name: rows[columns].to_numpy() for name, rows in exact.items()}
    tops = {item.item_name: item.max_stock_level for item in params.items}
    costs = {item.item_name: Decimal(item.unit_price) for item in params.items}
    wrong = []
    for step in table.index[1:]:
        if not table.loc[step, "scaled_marginal_value"] > 0:
            continue
        stock = {name: table.loc[step - 1, f"stock_level_{name}"] for name in logs}
        log_at_most = sum(logs[name][stock[name]] for name in logs)
        weights = [(value - max(log_at_most)).exp() for value in log_at_most]
        ratios = {
            name: sum(weights * (logs[name][stock[name] + 1] - logs[name][stock[name]])) / costs[name]
            for name in logs
            if stock[name] < tops[name]
        }
        # the list forms its benefits in doubles, so a tie to 12 digits is not a wrong purchase
        if ratios[table.loc[step, "item_purchased"]] < max(ratios.values()) * (1 - Decimal("1e-12")):
            wrong.append(step)
    return wrong


def test_every_spare_bought_by_rounding_is_at_a_recorded_step(monkeypatch):
    rng = np.random.default_rng(76)
    found = 0
    for _ in range(6):
        params = random_input(rng)
        table = analytic_shopping_list(params, raised_precision=True)
        with monkeypatch.context() as more_digits:
            more_digits.setattr("logistics_optim.precision.DECIMAL_DIGITS", 160)
            exact = item_tables(params, raised_precision=True)
            with localcontext(decimal_context()):
                wrong = wrongly_bought(params, table, exact)
        assert set(wrong) <= set(unresolved_steps(params, table))
        found += len(wrong)
    assert found >= 1


def test_the_list_stops_at_the_spare_reaching_the_cost_cap_or_when_every_item_is_bought_out():
    params = small()
    capped = shopping_list(item_tables(params), params.number_of_systems, 7.0)
    full = analytic_shopping_list(params)

    assert capped["cumulative_cost"].iloc[-2] < 7.0 <= capped["cumulative_cost"].iloc[-1]
    assert len(full) == 1 + sum(item.max_stock_level for item in params.items) == table_rows(params)
    assert len(capped) <= table_rows(params.model_copy(update={"cost_cap": 7.0}))


def test_the_core_table_has_the_contract_columns_and_two_stock_columns_per_item():
    table = analytic_shopping_list(small())

    assert list(table.columns[:7]) == [
        "item_purchased",
        "marginal_value",
        "scaled_marginal_value",
        "cumulative_cost",
        "expected_backorders",
        "availability",
        "expected_systems_down",
    ]
    assert list(table.filter(like="stock_level").columns) == [
        "stock_level_a",
        "stock_level_b",
        "stock_level_a_depot",
        "stock_level_b_depot",
    ]
    assert table.index.name == "step"
    assert table.loc[0, ["cumulative_cost", "stock_level_a", "stock_level_b"]].tolist() == [0, 0, 0]


def named(*names: str) -> DepotSingleSiteMultiLRUOperatingProgramRawInput:
    """The example's first items under these names."""
    items = [item.model_copy(update={"item_name": name}) for item, name in zip(EXAMPLE.items, names)]
    return DepotSingleSiteMultiLRUOperatingProgramRawInput(**EXAMPLE.model_dump() | {"items": [i.model_dump() for i in items]})


def test_an_item_named_as_anothers_depot_column_is_refused():
    message = "radar_depot and radar at the depot would share the result's column stock_level_radar_depot"

    with pytest.raises(ValidationError) as caught:
        named("pump", "radar_depot", "radar")

    (error,) = caught.value.errors()
    assert (error["loc"], error["type"]) == (("items", 1, "item_name"), "shared_stock_column")
    assert error["msg"].startswith(message)
    final = resolve(EXAMPLE)
    items = [i.model_copy(update={"item_name": n}) for i, n in zip(final.items, ("radar", "radar_depot"))]
    with pytest.raises(ValueError, match=message):
        DepotSingleSiteMultiLRUOperatingProgramInput(**final.model_dump() | {"items": [i.model_dump() for i in items]})


@pytest.mark.parametrize(
    "names", [("radar_depot", "pump"), ("radar", "radar_depot_depot"), ("radar_depot_depot", "radar"), ("a", "b")]
)
def test_names_that_share_no_column_are_accepted_and_drawn_by_their_total(names):
    table = analytic_shopping_list(resolve(named(*names)))
    plain = analytic_shopping_list(resolve(named("x", "y")))

    lines = plot_stock_levels_by_item(table).axes[0].get_lines()

    assert [line.get_label() for line in lines] == list(names)
    for line, name, other in zip(lines, names, ("x", "y"), strict=True):
        assert np.array_equal(line.get_ydata(), plain[f"stock_level_{other}"])
        assert np.array_equal(table[f"stock_level_{name}_depot"], plain[f"stock_level_{other}_depot"])
    assert (plain["stock_level_x"] != plain["stock_level_x_depot"]).any() and (plain["stock_level_x_depot"] > 0).any()


def test_availability_targets_read_the_availability_column():
    table = analytic_shopping_list(small())

    baskets = basket_for_availability_targets(table, [0.5, 0.9])

    for target, row in baskets.iterrows():
        assert row["achieved_availability"] >= target
        assert table.loc[: row["step"] - 1, "availability"].max() < target
    with pytest.raises(ValueError, match="no row of the table reaches"):
        basket_for_availability_targets(table.iloc[:1], [0.99])
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        basket_for_availability_targets(table, [1.0])


# --- precision, limits and checks ---


def test_raised_precision_gives_the_same_list_up_to_rounding():
    params = small()
    doubles = analytic_shopping_list(params)
    decimals = analytic_shopping_list(params, raised_precision=True)

    assert doubles.filter(like="stock").equals(decimals.filter(like="stock"))
    assert decimals["availability"].tolist() == pytest.approx(doubles["availability"].tolist(), abs=1e-13)
    assert decimals["expected_backorders"].tolist() == pytest.approx(doubles["expected_backorders"].tolist(), abs=1e-12)


def peak(factor: float) -> DepotSingleSiteMultiLRUOperatingProgramInput:
    program = [period.model_copy(update={"operating_hours_per_day": period.operating_hours_per_day * factor}) for period in ONE_PROGRAM]
    item = ONE_ITEM.model_copy(update={"max_stock_level": 3})
    return one().model_copy(update={"operating_program": program, "items": [item], "cost_cap": 3.0})


def test_a_large_pipeline_is_computed_in_doubles_as_at_raised_precision():
    # a site pipeline of 2,592 units with no depot stock: Pr(pipeline <= x) is below the range of a double
    params = peak(100.0)
    checks = precompute(None, params)
    table = analytic_shopping_list(params)
    raised = analytic_shopping_list(params, raised_precision=True)
    (item,) = params.items
    columns = log_confidence_columns(params.number_of_systems)

    assert sum(means_of(ONE_ITEM, params).values()) == pytest.approx(2592.0)
    assert all(check.level == "info" for check in checks)
    assert table.loc[0, "expected_backorders"] == pytest.approx(2592.0)
    assert table["expected_systems_down"].tolist() == pytest.approx([11.0] * 4)
    logs = item_table(params, item)[columns].to_numpy()
    assert (logs < -2000).all() and np.isfinite(logs).all()
    expected = item_table(params, item, raised_precision=True)[columns].to_numpy().astype(float)
    assert logs == pytest.approx(expected, rel=1e-14)
    # the benefits are differences of two such logarithms
    for column in ("scaled_marginal_value", "expected_backorders"):
        assert table[column].iloc[1:].tolist() == pytest.approx(raised[column].iloc[1:].tolist(), rel=1e-10), column


def test_a_pipeline_beyond_the_decimals_is_refused_only_at_raised_precision():
    params = peak(1e50)
    check_computable(params)
    precompute(None, params)
    analytic_shopping_list(params)

    for function in (check_computable, analytic_shopping_list, partial(precompute, None)):
        with pytest.raises(ValueError, match="lru: .* compute it without raised precision"):
            function(params, raised_precision=True)


def test_items_with_the_same_pipelines_share_a_table_computed_once(monkeypatch):
    params = resolve(EXAMPLE)
    first = params.items[0]
    same = first.model_copy(update={"item_name": "same", "unit_price": 3.5})
    deeper = first.model_copy(update={"item_name": "deeper", "max_stock_level": first.max_stock_level + 1})
    params = params.model_copy(update={"items": [first, same, deeper]})
    computed = []
    original = compute._item_table
    monkeypatch.setattr(
        model_9_tables, "_item_table", lambda p, item, *rest: (computed.append(item.item_name), original(p, item, *rest))[1]
    )

    tables = item_tables(params)

    assert computed == [first.item_name, "deeper"]
    pd.testing.assert_frame_equal(tables["same"], item_table(params, same))


def test_items_with_equal_pipelines_but_another_quantity_per_system_share_no_table():
    params = resolve(EXAMPLE)
    single = params.items[0].model_copy(update={"quantity_per_system": 1, "removals_per_operating_hour": 0.002})
    double = single.model_copy(update={"item_name": "double", "quantity_per_system": 2, "removals_per_operating_hour": 0.001})
    params = params.model_copy(update={"items": [single, double]})

    tables = item_tables(params)

    pd.testing.assert_frame_equal(tables["double"], item_table(params, double))
    assert tables["double"]["pipeline_mean"].tolist() == tables[single.item_name]["pipeline_mean"].tolist()
    assert (tables["double"]["log_confidence_1"] > tables[single.item_name]["log_confidence_1"]).any()


@pytest.mark.parametrize("top", [2, 60])
def test_the_bounds_work_counts_with_hold_at_every_depot_stock(top):
    params = resolve(EXAMPLE)
    hours = ProgramHours(params.operating_program)
    excesses = []
    for item in params.items:
        item = item.model_copy(update={"max_stock_level": top, "removals_per_operating_hour": 20 * item.removals_per_operating_hour})
        means = pipeline_means(item, hours, params.evaluation_day)
        least, ratio = compute._site_pipeline_bounds(params, means, top)
        depot = depot_table(params, item)
        local = means["site_repair"] + means["order_and_shipping"]
        mean = local + depot["expected_backorders"]
        excess = (depot["backorder_variance"] - depot["expected_backorders"]) / mean
        assert (mean >= least * (1 - 1e-12)).all() and (1 + excess <= ratio).all(), item.item_name
        excesses.append(excess.max())
    assert max(excesses) > 0.01


def test_confidences_next_to_1_keep_their_distance_from_it():
    # ln(1 - x) of an x of 1e-20 and less is x itself, where ln of the rounded confidence is 0
    params = resolve(EXAMPLE)
    item = params.items[0].model_copy(update={"max_stock_level": 60})
    columns = log_confidence_columns(params.number_of_systems)

    logs = item_table(params, item)[columns].to_numpy()
    expected = item_table(params, item, raised_precision=True)[columns].to_numpy()

    assert -1e-40 < logs[-1, -1] < 0
    resolved = expected.astype(float) < -1e-35
    assert logs[resolved] == pytest.approx(expected[resolved].astype(float), rel=1e-11, abs=0)


def test_a_pipeline_mean_beyond_a_double_is_refused_and_an_empty_one_is_0_however_long():
    item = ONE_ITEM.model_copy(update={"depot_repair_share": 1.0, "site_repair_turnaround_time": 10**12})
    params = one().model_copy(
        update={"items": [item], "operating_program": [OperatingPeriod(from_day=0, operating_hours_per_day=1e300)]}
    )
    assert means_of(item, params)["site_repair"] == 0.0

    beyond = params.model_copy(update={"items": [item.model_copy(update={"order_and_shipping_time": 10**11})]})
    with pytest.raises(ValueError, match="beyond the range of a double"):
        precompute(None, beyond)
    with pytest.raises(ValueError, match="beyond the range of a double"):
        analytic_shopping_list(beyond)


def test_finite_means_whose_sum_is_beyond_a_double_are_refused_naming_the_item():
    item = ONE_ITEM.model_copy(
        update={
            "removals_per_operating_hour": 1.0,
            "depot_repair_share": 0.5,
            "site_repair_turnaround_time": 2,
            "order_and_shipping_time": 2,
            "depot_repair_and_transit_time": 2,
            "max_stock_level": 0,
        }
    )
    params = one().model_copy(
        update={"items": [item], "operating_program": [OperatingPeriod(from_day=0, operating_hours_per_day=1e308)]}
    )

    assert all(math.isfinite(mean) for mean in means_of(item, params).values())
    for refused in (precompute, lambda _, p: analytic_shopping_list(p)):
        with pytest.raises(ValueError, match="lru: .* beyond the range of a double"):
            refused(None, params)
    assert work(params) == math.inf
    assert not raised_precision_needed(params, item)
    assert raised_precision_needed(params, item, raised_precision=True)


@pytest.mark.parametrize(("depot_repair_share", "pipeline", "mean"), [(0.0, "site_repair", 3e8), (1e-310, "order_and_shipping", 2e-302)])
def test_a_finite_mean_is_not_refused_where_its_hours_are_beyond_a_double(depot_repair_share, pipeline, mean):
    item = ONE_ITEM.model_copy(
        update={"removals_per_operating_hour": 1e-300, "depot_repair_share": depot_repair_share, "site_repair_turnaround_time": 3, "max_stock_level": 0}
    )
    params = one().model_copy(
        update={"items": [item], "operating_program": [OperatingPeriod(from_day=0, operating_hours_per_day=1e308)]}
    )

    assert ProgramHours(params.operating_program)(1, 3) == math.inf
    assert means_of(item, params)[pipeline] == pytest.approx(mean, rel=1e-15)
    check_computable(params)


def test_postcheck_reports_availability_below_zero_as_the_sources_count():
    params = peak(20.0)
    table = analytic_shopping_list(params)
    checks = postcheck(params, table)

    (below,) = [check for check in checks if "below 0" in check.finding]
    assert below.level == "warning" and not below.suggests_raised_precision
    assert table["availability"].iloc[0] == pytest.approx(1 - 11 / 10)


@pytest.mark.parametrize("raised_precision", [False, True])
def test_postcheck_finds_no_residue_in_the_example(raised_precision):
    params = resolve(EXAMPLE)
    table = analytic_shopping_list(params, raised_precision=raised_precision)

    assert [check.level for check in postcheck(params, table, raised_precision=raised_precision)] == ["info"]


def depot_only(removals_per_operating_hour: float, max_stock_level: int) -> DepotSingleSiteMultiLRUOperatingProgramInput:
    """One item every removed unit of which goes to the depot, with no order and
    shipping time: the site's pipeline is the depot's backorders alone."""
    item = LRUItem(
        item_name="a",
        unit_price=1.0,
        removals_per_operating_hour=removals_per_operating_hour,
        depot_repair_share=1.0,
        site_repair_turnaround_time=1,
        order_and_shipping_time=0,
        depot_repair_and_transit_time=20,
        max_stock_level=max_stock_level,
    )
    return DepotSingleSiteMultiLRUOperatingProgramInput(
        items=[item],
        operating_program=[OperatingPeriod(from_day=0, operating_hours_per_day=1.0)],
        evaluation_day=40,
        number_of_systems=1,
        cost_cap=1e9,
    )


def test_where_the_depot_variance_equals_its_mean_the_poisson_limit_is_used_and_not_recorded():
    # a depot pipeline of 2e-17 units: its backorders' variance and mean are equal as doubles
    params = depot_only(1e-18, 5)
    item = params.items[0]
    table = analytic_shopping_list(params)
    depot = depot_table(params, item)
    depot_stock = int(table["stock_level_a_depot"].iloc[-1])
    ebo, vbo = depot.loc[depot_stock, ["expected_backorders", "backorder_variance"]]
    assert depot_stock > 0 and ebo > 0 and vbo == ebo

    site = compute.site_table(params, item, depot_stock, ebo, vbo, 3)
    poisson = SingleSiteSingleLRUInput(demand_rate=ebo, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=3)
    pd.testing.assert_series_equal(
        site["expected_backorders"], backorder_table(poisson)["expected_backorders"], check_names=False
    )
    assert [check.level for check in postcheck(params, table)] == ["info"]


def test_postcheck_flags_a_depot_variance_below_its_mean_where_the_site_falls_back_to_the_poisson():
    # at raised precision the depot's recursions leave residue at deep depot stock
    params = depot_only(1e-7, 10)
    item = params.items[0]
    table = analytic_shopping_list(params, raised_precision=True)
    depot = depot_table(params, item, raised_precision=True)
    stock = table.loc[7, "stock_level_a_depot"]
    ebo, vbo = depot.loc[stock, ["expected_backorders", "backorder_variance"]]
    assert stock > 0 and 0 < vbo < ebo - Decimal(VARIANCE_TOLERANCE) * ebo
    assert item_table(params, item, raised_precision=True).loc[7, "pipeline_mean"] > 0
    assert compute._site_excess(params, stock, ebo, ebo, vbo) == 0

    checks = postcheck(params, table, raised_precision=True)

    (under,) = [check for check in checks if "depot's backorder variance" in check.finding]
    assert under.item == "a" and under.level == "warning" and not under.suggests_raised_precision
    assert under.finding.startswith("The depot's backorder variance of a is below its expected backorders")
    assert "in 1 of 11 rows" in under.finding and "the first at step 7" in under.finding
    assert "50-digit" in under.decision and "without raised precision" in under.decision
    assert "full availability" not in under.decision
    metric = params.model_copy(update={"approximation": "metric"})
    assert not [check for check in postcheck(metric, table, raised_precision=True) if "depot's" in check.finding]
    # the decision's remedy: in doubles the same input has no such row
    doubles = analytic_shopping_list(params)
    assert not [check for check in postcheck(params, doubles) if "depot's" in check.finding]


@pytest.mark.parametrize("variance", [0.5, -0.5])
def test_in_doubles_a_depot_variance_below_its_mean_or_zero_is_recorded_without_suggesting_raised_precision(
    monkeypatch, variance
):
    params = small()
    table = analytic_shopping_list(params)
    stock = int(table["stock_level_a_depot"].max())
    assert stock > 0
    original = compute._depot_table

    def depot_with_residue(item, means, in_decimal):
        depot = original(item, means, in_decimal)
        if item.item_name == "a":
            depot.loc[stock, "backorder_variance"] = variance * abs(depot.loc[stock, "expected_backorders"])
        return depot

    for module in (model_9_checks, model_9_tables):
        monkeypatch.setattr(module, "_depot_table", depot_with_residue)

    (under,) = [check for check in postcheck(params, table) if "depot's backorder variance" in check.finding]
    rows = int((table["stock_level_a_depot"] == stock).sum())
    assert under.item == "a" and f"in {rows} of {len(table)} rows" in under.finding
    assert under.level == "warning" and not under.suggests_raised_precision
    assert "Raised precision would not remove it" in under.decision


def test_postcheck_reports_residue_in_doubles_with_raised_precision_as_the_remedy():
    params = resolve(EXAMPLE)
    table = analytic_shopping_list(params)
    table.loc[5, "expected_backorders"] = -1e-15

    checks = postcheck(params, table)

    assert checks and all(check.level == "warning" and check.suggests_raised_precision for check in checks)
    assert not any(check.suggests_raised_precision for check in postcheck(params, table, raised_precision=True))


def test_postcheck_reports_availability_falling_at_a_step():
    params = small()
    table = analytic_shopping_list(params)
    table.loc[5, "availability"] = table.loc[4, "availability"] - 0.01

    (fall,) = [check for check in postcheck(params, table) if "goes down by more than" in check.finding]
    assert fall.level == "warning" and "step 5" in fall.finding


def test_precompute_records_paths_pipelines_precision_and_approximation():
    params = resolve(EXAMPLE)
    checks = checks_frame(precompute(EXAMPLE, params))

    assert set(checks["level"]) == {"info"}
    assert checks["item"].tolist().count("radar") == 3
    assert "day 10" in checks.loc[checks["item"] == "radar", "finding"].iloc[1]
    assert checks["finding"].iloc[-1] == "The approximation is vari-metric."


def test_work_and_table_rows_need_no_computation():
    params = resolve(EXAMPLE)

    assert table_rows(params) == len(analytic_shopping_list(params))
    assert 0 < work(params) < work(params, raised_precision=True)
    assert work(params.model_copy(update={"number_of_systems": 400})) > work(params)


# --- raw input ---


def raw_item(**update) -> ItemRawInput:
    values = {
        "item_name": "x",
        "unit_price": 1.0,
        "mtbr_hours": 100.0,
        "depot_repair_share": 0.5,
        "site_repair_turnaround_time": 2.0,
        "order_and_shipping_time": 3.0,
        "depot_repair_and_transit_time": 4.0,
    }
    return ItemRawInput(**(values | update))


def test_removal_rate_paths_and_their_disagreement():
    both = raw_item(removals_per_1000_hours=12.0)
    (used, other) = both.path_checks()

    assert raw_item(mtbr_hours=None, removals_per_1000_hours=10.0).path_checks()[0].decision.startswith(
        "They are taken from the removal_rate path: 0.01"
    )
    assert used.level == "info" and other.level == "warning"
    assert raw_item(removals_per_1000_hours=10.0).path_checks()[1:] == []
    with pytest.raises(ValidationError, match="mtbr_hours, or removals_per_1000_hours"):
        raw_item(mtbr_hours=None)


def test_times_convert_to_whole_days_or_are_refused():
    assert raw_item(site_repair_turnaround_time=1.0, site_repair_turnaround_time_unit="week").days("site_repair_turnaround_time") == 7
    assert raw_item(order_and_shipping_time=72.0, order_and_shipping_time_unit="hour").days("order_and_shipping_time") == 3
    with pytest.raises(ValidationError, match="depot_repair_and_transit_time must be a whole number of days.*round it"):
        raw_item(depot_repair_and_transit_time=36.0, depot_repair_and_transit_time_unit="hour")


def test_a_time_too_large_to_convert_is_a_validation_error_on_its_sheet():
    with pytest.raises(ValidationError) as error:
        raw_item(depot_repair_and_transit_time=1e307)
    assert error.value.errors()[0]["type"] == "too_many_days"

    spec = get_model(NAME)
    frames = spec.tabular.to_frames(EXAMPLE)
    frames["items"].loc[1, "depot_repair_and_transit_time"] = 1e307
    with pytest.raises(TabularInputError) as error:
        spec.tabular.from_frames(frames)
    (problem,) = error.value.problems
    assert (problem.sheet, problem.row) == ("items", 1)


@pytest.mark.parametrize(
    ("days", "kind"),
    [([0, 3, 3], "repeated_from_day"), ([1, 4], "no_day_0")],
)
def test_the_program_needs_day_0_and_distinct_days(days, kind):
    with pytest.raises(ValidationError) as error:
        DepotSingleSiteMultiLRUOperatingProgramRawInput.model_validate(
            EXAMPLE.model_dump() | {"operating_program": [{"from_day": d, "operating_hours_per_day": 1.0} for d in days]}
        )
    assert error.value.errors()[0]["type"] == kind


def test_item_names_must_differ():
    with pytest.raises(ValidationError, match="repeated: x"):
        DepotSingleSiteMultiLRUOperatingProgramRawInput(
            items=[raw_item(), raw_item()],
            operating_program=[OperatingPeriodRawInput(from_day=0, operating_hours_per_day=1.0)],
            evaluation_day=0,
            number_of_systems=1,
        )


def test_resolve_fills_horizons_and_cost_cap_and_reads_the_approximation_in_any_case():
    raw = DepotSingleSiteMultiLRUOperatingProgramRawInput.model_validate(EXAMPLE.model_dump() | {"approximation": " METRIC "})
    params = resolve(raw)

    assert params.approximation == "metric"
    assert [item.max_stock_level for item in params.items] == [60, 46, 38, 44]
    assert params.cost_cap == sum(item.max_stock_level * item.unit_price for item in params.items)
    hydraulic = params.items[2]
    assert (hydraulic.site_repair_turnaround_time, hydraulic.order_and_shipping_time) == (2, 7)


def test_the_example_round_trips_through_its_sheets():
    spec = get_model(NAME)
    frames = spec.tabular.to_frames(EXAMPLE)

    assert set(frames) == {"items", "operating_program", "settings"}
    assert len(frames["operating_program"]) == 3
    assert spec.tabular.from_frames(frames) == EXAMPLE


def test_a_bad_period_is_located_on_the_operating_program_sheet():
    spec = get_model(NAME)
    frames = spec.tabular.to_frames(EXAMPLE)
    frames["operating_program"].loc[1, "operating_hours_per_day"] = -1.0

    with pytest.raises(TabularInputError) as error:
        spec.tabular.from_frames(frames)
    (problem,) = error.value.problems
    assert (problem.sheet, problem.row, problem.column) == ("operating_program", 1, "operating_hours_per_day")


def test_plots_return_figures():
    table = analytic_shopping_list(small())

    assert plot_availability_curve(table).axes
    assert plot_efficient_curve(table).axes
    assert [line.get_label() for line in plot_stock_levels_by_item(table).axes[0].get_lines()] == ["a", "b"]


@pytest.mark.parametrize(
    ("change", "refused"),
    [
        ({0: {"max_stock_level": 10**400}}, "radar"),
        ({0: {"max_stock_level": 10**300, "unit_price": 1e10}}, "radar"),
        ({i: {"max_stock_level": 10**300, "unit_price": 1.5e8} for i in (0, 1)}, "every item"),
        ({0: {"mtbr_hours": 1e-303, "unit_price": 1e3}}, "radar"),
    ],
    ids=["horizon_beyond_doubles", "item_cost_beyond_doubles", "total_beyond_doubles", "default_horizon"],
)
def test_a_default_cost_cap_beyond_doubles_is_refused(change, refused):
    spec = get_model(NAME)
    values = spec.example.model_dump() | {"cost_cap": None}
    for index, update in change.items():
        values["items"][index] |= update

    with pytest.raises(ValueError) as error:
        spec.resolve(spec.raw_input.model_validate(values))
    message = str(error.value)
    total = "cost_cap is left blank, and its default, the cost of buying every item up to its max_stock_level"
    item = f"{refused}: cost_cap is left blank, and its default, the cost of buying this item up to its max_stock_level"
    assert message.startswith(total if refused == "every item" else item)
    assert "is not a finite number" in message and message.endswith("give cost_cap, or a lower max_stock_level")
    assert "Input" not in message
    assert spec.resolve(spec.raw_input.model_validate(values | {"cost_cap": 1e6})).cost_cap == 1e6


@pytest.mark.parametrize("raised_precision", [False, True])
def test_from_the_pipelines_means_every_step_is_still_the_greedy_one(raised_precision):
    params = small()
    starts = {item.item_name: math.floor(sum(means_of(item, params).values())) for item in params.items}
    on = params.model_copy(
        update={"items": [item.model_copy(update={"start_at_pipeline_mean": True}) for item in params.items]}
    )

    table = analytic_shopping_list(on, raised_precision=raised_precision)

    assert {name: int(table[f"stock_level_{name}"].iloc[0]) for name in starts} == starts
    assert min(starts.values()) > 0
    assert_every_step_is_the_greedy_one(params, item_tables(params), table)
    costs = table["stock_level_a"] * 2.0 + table["stock_level_b"] * 1.0
    assert table["cumulative_cost"].tolist() == costs.tolist() and costs.iloc[-1] <= params.cost_cap


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: raw -> resolve -> item tables on the evaluation
    day -> shopping list -> availability targets -> outputs, written to real
    files for hand inspection."""
    raw_input = EXAMPLE
    params = resolve(raw_input)
    checks = precompute(raw_input, params)
    tables = item_tables(params)
    table = shopping_list(tables, params.number_of_systems, params.cost_cap)
    checks += postcheck(params, table)
    baskets = basket_for_availability_targets(table, [0.80, 0.90, 0.95])

    output_dir = write_end_to_end_outputs(
        NAME,
        raw_input=pd.DataFrame([item.model_dump() for item in raw_input.items]).assign(
            **raw_input.model_dump(exclude={"items", "operating_program"}),
            operating_program=str([period.model_dump() for period in raw_input.operating_program]),
        ),
        sheets={
            "shopping_list": table,
            "availability_targets": baskets,
            "checks": checks_frame(checks),
            **{f"item_{name}": item.drop(columns="item") for name, item in tables.items()},
        },
        figures={
            "availability_curve": plot_availability_curve(table),
            "efficient_curve": plot_efficient_curve(table),
            "stock_levels_by_item": plot_stock_levels_by_item(table),
        },
    )

    assert (baskets[[f"stock_level_{item.item_name}" for item in params.items]] > 0).all().all()
    for name in ("input.csv", "outputs.xlsx", "availability_curve.png", "efficient_curve.png", "stock_levels_by_item.png"):
        assert (output_dir / name).exists()
