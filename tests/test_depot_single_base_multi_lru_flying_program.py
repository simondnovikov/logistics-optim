import itertools
import math

import pandas as pd
import pytest
from e2e_helpers import write_end_to_end_outputs
from pydantic import ValidationError

from logistics_optim.checks import checks_frame
from logistics_optim.models.depot_single_base_multi_lru_flying_program import (
    EXAMPLE,
    DepotSingleBaseMultiLRUFlyingProgramInput,
    DepotSingleBaseMultiLRUFlyingProgramRawInput,
    FlyingPeriod,
    FlyingPeriodRawInput,
    ItemRawInput,
    LRUItem,
    analytic_shopping_list,
    base_table,
    basket_for_availability_targets,
    check_computable,
    depot_table,
    flying_hours,
    item_table,
    item_tables,
    pipeline_means,
    postcheck,
    precompute,
    resolve,
    shopping_list,
    table_rows,
    work,
)
from logistics_optim.models.depot_single_base_multi_lru_flying_program.plots import (
    plot_availability_curve,
    plot_efficient_curve,
    plot_stock_levels_by_item,
)
from logistics_optim.registry import get_model
from logistics_optim.tabular import TabularInputError

NAME = "depot_single_base_multi_lru_flying_program"


def poisson_pmf(mean: float, k: int) -> float:
    return math.exp(k * math.log(mean) - mean - math.lgamma(k + 1)) if mean > 0 else float(k == 0)


def negative_binomial_pmf(mean: float, ratio: float, k: int) -> float:
    """Failures before r = mean / (ratio - 1) successes of probability 1 /
    ratio: mean `mean`, variance `ratio * mean`."""
    r = mean / (ratio - 1)
    return math.exp(
        math.lgamma(k + r) - math.lgamma(r) - math.lgamma(k + 1) - r * math.log(ratio) + k * math.log1p(-1 / ratio)
    )


# Slay et al. 1996, Appendix B (PDF 126-132): Table B-1's flying program and Table B-2's item
APPENDIX_B_PROGRAM = [
    FlyingPeriod(from_day=0, flying_hours_per_day=100.0),
    FlyingPeriod(from_day=1, flying_hours_per_day=600.0),
    FlyingPeriod(from_day=6, flying_hours_per_day=400.0),
]
APPENDIX_B_ITEM = LRUItem(
    item_name="lru",
    unit_cost=1.0,
    failures_per_flying_hour=0.01,
    nrts_share=0.5,
    base_repair_time=5,
    order_and_ship_time=3,
    depot_repair_time=10,
    max_stock_level=40,
)


def appendix_b(approximation: str = "vari-metric") -> DepotSingleBaseMultiLRUFlyingProgramInput:
    return DepotSingleBaseMultiLRUFlyingProgramInput(
        items=[APPENDIX_B_ITEM],
        flying_program=APPENDIX_B_PROGRAM,
        evaluation_day=6,
        number_of_systems=10,
        cost_cap=40.0,
        approximation=approximation,
    )


def small(approximation: str = "vari-metric", number_of_systems: int = 3) -> DepotSingleBaseMultiLRUFlyingProgramInput:
    return DepotSingleBaseMultiLRUFlyingProgramInput(
        items=[
            LRUItem(
                item_name="a",
                unit_cost=2.0,
                failures_per_flying_hour=0.02,
                nrts_share=0.6,
                base_repair_time=2,
                order_and_ship_time=2,
                depot_repair_time=6,
                max_stock_level=9,
            ),
            LRUItem(
                item_name="b",
                unit_cost=1.0,
                failures_per_flying_hour=0.01,
                quantity_per_system=2,
                nrts_share=0.3,
                base_repair_time=3,
                order_and_ship_time=1,
                depot_repair_time=4,
                max_stock_level=8,
            ),
        ],
        flying_program=[
            FlyingPeriod(from_day=0, flying_hours_per_day=20.0),
            FlyingPeriod(from_day=2, flying_hours_per_day=90.0),
            FlyingPeriod(from_day=5, flying_hours_per_day=50.0),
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
    """The base's pipeline distribution at this depot stock, from the
    pipelines' means summed day by day and the depot moments summed term by
    term (3-10, 3-11, 3-15)."""
    means = pipeline_means(item, params.flying_program, params.evaluation_day)
    depot_mean, depot_variance = direct_depot_moments(means["depot_repair"], depot_stock)
    mean = means["base_repair"] + means["order_and_ship"] + depot_mean
    variance = means["base_repair"] + means["order_and_ship"] + depot_variance
    if params.approximation == "metric" or depot_stock == 0 or variance <= mean:
        return lambda k: poisson_pmf(mean, k)
    return lambda k: negative_binomial_pmf(mean, variance / mean, k)


def direct_ebo(pmf, stock: int, terms: int = 300) -> float:
    return sum((k - stock) * pmf(k) for k in range(stock + 1, stock + terms))


def direct_cdf(pmf, upto: int) -> float:
    return sum(pmf(k) for k in range(upto + 1))


# --- the source's numbers ---


def test_appendix_b_pipelines_on_day_6():
    """Slay et al. 1996, pp. B-4 to B-6 (PDF 127-129): BRpipe(0) = 2.5,
    BRpipe(6) = 14, OSpipe(6) = 8, DRpipe(3) = 12.5, Bpipe(6) = 34.5."""
    assert pipeline_means(APPENDIX_B_ITEM, APPENDIX_B_PROGRAM, 0)["base_repair"] == pytest.approx(2.5)
    means = pipeline_means(APPENDIX_B_ITEM, APPENDIX_B_PROGRAM, 6)

    assert means == pytest.approx({"base_repair": 14.0, "order_and_ship": 8.0, "depot_repair": 12.5})
    assert sum(means.values()) == pytest.approx(34.5)


def test_appendix_b_backorders_with_no_depot_stock():
    """Slay et al. 1996, pp. B-6, B-7 (PDF 129-130): with s0 = 0 the base's
    pipeline on day 6 is Poisson with mean 34.5, and with s = 30
    Pr(BO = 0) = 0.253, Pr(BO = 5) = 0.0670, Pr(BO <= 5) = 0.578 and
    EBO = 5.21."""
    params = appendix_b()
    depot = depot_table(params, APPENDIX_B_ITEM)
    table = base_table(params, APPENDIX_B_ITEM, 0, depot.loc[0, "expected_backorders"], depot.loc[0, "backorder_variance"], 40)

    assert depot.loc[0, ["expected_backorders", "backorder_variance"]].tolist() == pytest.approx([12.5, 12.5])
    assert 1 - table.loc[30, "shortage_prob"] == pytest.approx(0.253, abs=5e-4)
    assert table.loc[35, "p"] == pytest.approx(0.0670, abs=5e-5)
    assert 1 - table.loc[35, "shortage_prob"] == pytest.approx(0.578, abs=5e-4)
    assert table.loc[0, "expected_backorders"] == pytest.approx(34.5)
    assert table.loc[30, "expected_backorders"] == pytest.approx(5.21, abs=5e-3)


def test_appendix_b_backorders_with_one_spare_at_the_depot():
    """Slay et al. 1996, pp. B-7 to B-9 (PDF 130-132): with s0 = 1,
    DEBO(1, 3) = 11.5, DE2BO(1, 3) = 144.75 and VDBO(1, 3) = 12.5, so the
    base's pipeline on day 6 has mean 33.5, variance 34.5 and VMR 1.02985;
    as a negative binomial with s = 30 it gives Pr(BO = 0) = 0.313,
    Pr(BO = 5) = 0.0642, Pr(BO <= 5) = 0.643 and EBO = 4.46."""
    params = appendix_b()
    depot = depot_table(params, APPENDIX_B_ITEM)
    debo, vdbo = depot.loc[1, ["expected_backorders", "backorder_variance"]]
    table = base_table(params, APPENDIX_B_ITEM, 1, debo, vdbo, 40)
    row = item_table(params, APPENDIX_B_ITEM)

    assert debo == pytest.approx(11.5, abs=5e-5)
    assert vdbo + debo**2 == pytest.approx(144.75, abs=5e-3)
    assert vdbo == pytest.approx(12.5, abs=5e-4)
    assert 14 + 8 + debo == pytest.approx(33.5, abs=5e-5)
    assert (14 + 8 + vdbo) / (14 + 8 + debo) == pytest.approx(1.02985, abs=5e-6)
    assert 1 - table.loc[30, "shortage_prob"] == pytest.approx(0.313, abs=5e-4)
    assert table.loc[35, "p"] == pytest.approx(0.0642, abs=5e-5)
    assert 1 - table.loc[35, "shortage_prob"] == pytest.approx(0.643, abs=5e-4)
    assert table.loc[30, "expected_backorders"] == pytest.approx(4.46, abs=5e-3)
    # adding the spare at the depot rather than the base is not the split the model chooses at 31
    assert row.loc[31, "expected_backorders"] <= table.loc[30, "expected_backorders"]


def test_appendix_b_from_the_raw_input():
    raw = DepotSingleBaseMultiLRUFlyingProgramRawInput(
        items=[
            ItemRawInput(
                item_name="lru",
                unit_cost=1.0,
                mtbr_hours=100.0,
                nrts_share=0.5,
                base_repair_time=120.0,
                base_repair_time_unit="hour",
                order_and_ship_time=3.0,
                depot_repair_time=10.0,
            )
        ],
        flying_program=[
            FlyingPeriodRawInput(from_day=6, flying_hours_per_day=400.0),
            FlyingPeriodRawInput(from_day=0, flying_hours_per_day=100.0),
            FlyingPeriodRawInput(from_day=1, flying_hours_per_day=600.0),
        ],
        evaluation_day=6,
        number_of_systems=10,
    )
    params = resolve(raw)

    assert params.items[0].model_dump(exclude={"max_stock_level"}) == APPENDIX_B_ITEM.model_dump(
        exclude={"max_stock_level"}
    )
    assert params.flying_program == APPENDIX_B_PROGRAM
    table = item_table(params, params.items[0])
    # 31 spares split best: no worse than 30 at the base and 1 at the depot
    assert table.loc[31, "expected_backorders"] <= 4.46 + 5e-3


# --- the pipelines against Hillestad and Carrillo's closed forms ---


def integrated_demand(program: list[FlyingPeriod], rate_per_hour: float, start: float, end: float, steps: int = 400) -> float:
    """The integral of the demand intensity over (start, end], the intensity
    on day k being the rate times the day's flying hours on (k - 1, k], by
    a midpoint sum."""
    days = {period.from_day: period.flying_hours_per_day for period in program}

    def intensity(t: float) -> float:
        day = math.ceil(t)
        hours = days[max(d for d in days if d <= max(day, 0))]
        return rate_per_hour * hours

    width = (end - start) / (steps * max(end - start, 1))
    count = round((end - start) / width) if end > start else 0
    return sum(intensity(start + (i + 0.5) * width) for i in range(count)) * width


@pytest.mark.parametrize("day", [0, 1, 3, 6, 9, 30])
def test_pipeline_means_are_the_integral_of_the_intensity_over_the_service_time(day):
    """Hillestad and Carrillo 1980 (pp. 7-8, PDF 16-17): with ample repair
    capacity the number in a service of fixed length d started by a
    nonhomogeneous Poisson process is Poisson with mean the integral of the
    intensity over the last d (Appendix A, cases B and E, PDF 36-37)."""
    item = small().items[0]
    program = small().flying_program
    rate = item.failures_per_flying_hour * item.quantity_per_system
    means = pipeline_means(item, program, day)
    ost, drt = item.order_and_ship_time, item.depot_repair_time

    assert means["base_repair"] == pytest.approx(
        (1 - item.nrts_share) * integrated_demand(program, rate, day - item.base_repair_time, day), rel=1e-9
    )
    assert means["order_and_ship"] == pytest.approx(item.nrts_share * integrated_demand(program, rate, day - ost, day), rel=1e-9)
    assert means["depot_repair"] == pytest.approx(
        item.nrts_share * integrated_demand(program, rate, day - ost - drt, day - ost), rel=1e-9
    )


@pytest.mark.parametrize("day", range(9))
def test_demand_starting_on_day_1_fills_a_fixed_service_linearly(day):
    """Hillestad and Carrillo 1980, Appendix A (PDF 35-37): no demand before
    time 0 and constant demand m after it fill a service of fixed length d
    to m * min(t, d)."""
    item = APPENDIX_B_ITEM
    program = [FlyingPeriod(from_day=0, flying_hours_per_day=0.0), FlyingPeriod(from_day=1, flying_hours_per_day=300.0)]
    m = item.failures_per_flying_hour * 300.0

    means = pipeline_means(item, program, day)

    assert means["base_repair"] == pytest.approx(m * 0.5 * min(day, item.base_repair_time))
    assert means["order_and_ship"] == pytest.approx(m * 0.5 * min(day, item.order_and_ship_time))
    assert means["depot_repair"] == pytest.approx(m * 0.5 * min(max(day - 3, 0), item.depot_repair_time))


def test_flying_hours_add_up_days_before_0_at_the_day_0_rate():
    assert flying_hours(APPENDIX_B_PROGRAM, -6, 3) == 7 * 100 + 3 * 600
    assert flying_hours(APPENDIX_B_PROGRAM, 4, 20) == 2 * 600 + 15 * 400
    assert flying_hours(APPENDIX_B_PROGRAM, 5, 4) == 0


def test_with_no_depot_stock_the_base_pipeline_is_the_sum_of_three_poissons():
    """Hillestad and Carrillo's theorem for each pipeline and their
    independence (Slay et al. 1996, Section 3.3.3): with s0 = 0 the base's
    pipeline is the convolution of three Poisson distributions."""
    params = small()
    for item in params.items:
        means = pipeline_means(item, params.flying_program, params.evaluation_day)
        terms = 80
        parts = [[poisson_pmf(mean, k) for k in range(terms)] for mean in means.values()]
        convolution = [
            sum(parts[0][i] * parts[1][j] * parts[2][k - i - j] for i in range(k + 1) for j in range(k + 1 - i))
            for k in range(terms)
        ]
        depot = depot_table(params, item)
        table = base_table(params, item, 0, depot.loc[0, "expected_backorders"], depot.loc[0, "backorder_variance"], 20)

        assert table["p"].tolist() == pytest.approx(convolution[:21], abs=1e-14)


# --- depot, split and confidences against direct sums ---


@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_item_tables_match_direct_sums(approximation):
    params = small(approximation)
    for item in params.items:
        table = item_table(params, item)
        means = pipeline_means(item, params.flying_program, params.evaluation_day)
        for total in range(item.max_stock_level + 1):
            ebos = {s0: direct_ebo(direct_pmf(params, item, s0), total - s0) for s0 in range(total + 1)}
            best = min(ebos, key=ebos.get)
            row = table.loc[total]
            depot_mean, depot_variance = direct_depot_moments(means["depot_repair"], int(row["depot_stock_level"]))

            assert ebos[int(row["depot_stock_level"])] == pytest.approx(ebos[best], abs=1e-12)
            assert row["base_stock_level"] == total - row["depot_stock_level"]
            assert row["expected_backorders"] == pytest.approx(ebos[best], abs=1e-12)
            assert row[["depot_expected_backorders", "depot_backorder_variance"]].tolist() == pytest.approx(
                [depot_mean, depot_variance], abs=1e-12
            )
            local = means["base_repair"] + means["order_and_ship"]
            assert row["pipeline_mean"] == pytest.approx(local + depot_mean, abs=1e-12)
            pmf = direct_pmf(params, item, int(row["depot_stock_level"]))
            for d in range(params.number_of_systems + 1):
                upto = int(row["base_stock_level"]) + d * item.quantity_per_system
                assert row[f"confidence_{d}"] == pytest.approx(direct_cdf(pmf, upto), abs=1e-12)


def test_the_split_moves_spares_to_the_depot_where_that_lowers_base_backorders():
    table = item_table(appendix_b(), APPENDIX_B_ITEM)

    assert table["depot_stock_level"].max() > 0
    assert (table["expected_backorders"].diff().dropna() <= 0).all()


def test_with_nothing_sent_to_the_depot_no_spare_is_held_there():
    item = APPENDIX_B_ITEM.model_copy(update={"nrts_share": 0.0})
    params = appendix_b().model_copy(update={"items": [item]})
    table = item_table(params, item)

    assert (table["depot_stock_level"] == 0).all()
    assert table.loc[0, "expected_backorders"] == pytest.approx(
        pipeline_means(item, params.flying_program, 6)["base_repair"]
    )


def test_an_item_with_no_demand_in_its_pipelines_has_none_backordered():
    program = [FlyingPeriod(from_day=0, flying_hours_per_day=0.0), FlyingPeriod(from_day=20, flying_hours_per_day=50.0)]
    params = appendix_b().model_copy(update={"flying_program": program})
    table = item_table(params, APPENDIX_B_ITEM)

    assert (table["expected_backorders"] == 0).all()
    assert (table.filter(like="confidence_") == 1).all().all()


# --- availability with cannibalization ---


def test_expected_systems_down_is_the_expected_most_systems_down_for_any_item():
    """Slay et al. 1996, eqs. 4-1 to 4-8 and 4-13 (PDF 72-73, 76): with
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
            base = total - depot
            backorders = [direct_cdf(pmf, base)] + [pmf(base + k) for k in range(1, 60)]
            pmfs.append((item.quantity_per_system, backorders))
        expected = sum(
            p1 * p2 * min(max(math.ceil(b1 / q1), math.ceil(b2 / q2)), params.number_of_systems + 1)
            for (q1, bo1), (q2, bo2) in [tuple(pmfs)]
            for (b1, p1), (b2, p2) in itertools.product(enumerate(bo1), enumerate(bo2))
        )

        assert row["expected_systems_down"] == pytest.approx(expected, abs=1e-10)
        assert row["availability"] == pytest.approx(1 - expected / params.number_of_systems, abs=1e-12)


def log_confidence(table: pd.DataFrame, stock: int, d: int) -> float:
    return math.log(table.loc[stock, f"confidence_{d}"])


def test_each_step_buys_the_spare_with_the_largest_greedy_benefit_per_cost():
    """Slay et al. 1996, eqs. 4-19 and 4-20 (PDF 77): B_j = sum over D of
    Pr(NMCS <= D) x the change in ln Pr(NMCS_j <= D), divided by the unit
    cost, here with explicit loops over the item tables."""
    params = small()
    tables = item_tables(params)
    table = shopping_list(tables, params.number_of_systems, params.cost_cap)
    names = list(tables)
    for step in range(1, len(table)):
        before = {name: int(table.loc[step - 1, f"stock_level_{name}"]) for name in names}
        weights = [
            math.prod(tables[name].loc[before[name], f"confidence_{d}"] for name in names)
            for d in range(params.number_of_systems + 1)
        ]
        ratios = {
            name: sum(
                w * (log_confidence(tables[name], before[name] + 1, d) - log_confidence(tables[name], before[name], d))
                for d, w in enumerate(weights)
            )
            / tables[name]["unit_cost"].iloc[0]
            for name in names
            if before[name] < len(tables[name]) - 1
        }
        bought = table.loc[step, "item_purchased"]

        assert ratios[bought] == pytest.approx(max(ratios.values()), rel=1e-9, abs=1e-15)
        assert table.loc[step, "marginal_value"] == pytest.approx(ratios[bought], rel=1e-9, abs=1e-15)
        after = {name: int(table.loc[step, f"stock_level_{name}"]) for name in names}
        assert after == before | {bought: before[bought] + 1}
        assert table.loc[step, "expected_backorders"] == pytest.approx(
            sum(tables[name].loc[after[name], "expected_backorders"] for name in names), abs=1e-12
        )
        for name in names:
            assert table.loc[step, f"depot_stock_{name}"] == tables[name].loc[after[name], "depot_stock_level"]


def test_the_list_stops_at_the_spare_reaching_the_cost_cap_or_when_every_item_is_bought_out():
    params = small()
    capped = shopping_list(item_tables(params), params.number_of_systems, 7.0)
    full = analytic_shopping_list(params)

    assert capped["cumulative_cost"].iloc[-2] < 7.0 <= capped["cumulative_cost"].iloc[-1]
    assert len(full) == 1 + sum(item.max_stock_level for item in params.items) == table_rows(params)
    assert len(capped) <= table_rows(params.model_copy(update={"cost_cap": 7.0}))


def test_the_core_table_has_the_contract_columns_and_one_stock_column_per_item():
    table = analytic_shopping_list(small())

    assert list(table.columns[:6]) == [
        "item_purchased",
        "marginal_value",
        "cumulative_cost",
        "expected_backorders",
        "availability",
        "expected_systems_down",
    ]
    assert list(table.filter(like="stock_level").columns) == ["stock_level_a", "stock_level_b"]
    assert table.index.name == "step"
    assert table.loc[0, ["cumulative_cost", "stock_level_a", "stock_level_b"]].tolist() == [0, 0, 0]


def test_availability_targets_read_the_availability_column():
    table = analytic_shopping_list(small())

    baskets = basket_for_availability_targets(table, 3, [0.5, 0.9])

    for target, row in baskets.iterrows():
        assert row["achieved_availability"] >= target
        assert table.loc[: row["step"] - 1, "availability"].max() < target
    with pytest.raises(ValueError, match="no step"):
        basket_for_availability_targets(table.iloc[:1], 3, [0.99])
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        basket_for_availability_targets(table, 3, [1.0])


# --- precision, limits and checks ---


def test_raised_precision_gives_the_same_list_up_to_rounding():
    params = small()
    doubles = analytic_shopping_list(params)
    decimals = analytic_shopping_list(params, raised_precision=True)

    assert doubles.filter(like="stock").equals(decimals.filter(like="stock"))
    assert decimals["availability"].tolist() == pytest.approx(doubles["availability"].tolist(), abs=1e-13)
    assert decimals["expected_backorders"].tolist() == pytest.approx(doubles["expected_backorders"].tolist(), abs=1e-12)


def surge(factor: float) -> DepotSingleBaseMultiLRUFlyingProgramInput:
    program = [period.model_copy(update={"flying_hours_per_day": period.flying_hours_per_day * factor}) for period in APPENDIX_B_PROGRAM]
    item = APPENDIX_B_ITEM.model_copy(update={"max_stock_level": 3})
    return appendix_b().model_copy(update={"flying_program": program, "items": [item], "cost_cap": 3.0})


def test_a_pipeline_above_500_is_computed_in_decimal_and_recorded():
    params = surge(20.0)  # a base pipeline of 690 units with no depot stock
    checks = precompute(None, params)
    table = analytic_shopping_list(params)

    assert any(check.level == "warning" and "decimal" in check.decision for check in checks)
    assert table.loc[0, "expected_backorders"] == pytest.approx(690.0)
    assert table["expected_systems_down"].tolist() == pytest.approx([11.0] * 4)


def test_a_pipeline_beyond_decimal_range_is_refused_before_computing():
    params = surge(1e20)

    with pytest.raises(ValueError, match="beyond the range"):
        check_computable(params)
    with pytest.raises(ValueError, match="beyond the range"):
        analytic_shopping_list(params)
    with pytest.raises(ValueError, match="beyond the range"):
        precompute(None, params)


def test_postcheck_reports_availability_below_zero_as_the_sources_count():
    params = surge(20.0)
    table = analytic_shopping_list(params)
    checks = postcheck(params, table)

    (below,) = [check for check in checks if "below 0" in check.finding]
    assert below.level == "warning" and not below.suggests_raised_precision
    assert table["availability"].iloc[0] == pytest.approx(1 - 11 / 10)


def test_postcheck_reports_residue_in_doubles_and_none_at_raised_precision():
    params = resolve(EXAMPLE)
    doubles = postcheck(params, analytic_shopping_list(params))
    raised = postcheck(params, analytic_shopping_list(params, raised_precision=True), raised_precision=True)

    assert any(check.suggests_raised_precision for check in doubles)
    assert [check.level for check in raised] == ["info"]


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
        "unit_cost": 1.0,
        "mtbr_hours": 100.0,
        "nrts_share": 0.5,
        "base_repair_time": 2.0,
        "order_and_ship_time": 3.0,
        "depot_repair_time": 4.0,
    }
    return ItemRawInput(**(values | update))


def test_failure_rate_paths_and_their_disagreement():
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
    assert raw_item(base_repair_time=1.0, base_repair_time_unit="week").days("base_repair_time") == 7
    assert raw_item(order_and_ship_time=72.0, order_and_ship_time_unit="hour").days("order_and_ship_time") == 3
    with pytest.raises(ValidationError, match="depot_repair_time must be a whole number of days"):
        raw_item(depot_repair_time=36.0, depot_repair_time_unit="hour")


@pytest.mark.parametrize(
    ("days", "kind"),
    [([0, 3, 3], "repeated_from_day"), ([1, 4], "no_day_0")],
)
def test_the_program_needs_day_0_and_distinct_days(days, kind):
    with pytest.raises(ValidationError) as error:
        DepotSingleBaseMultiLRUFlyingProgramRawInput.model_validate(
            EXAMPLE.model_dump() | {"flying_program": [{"from_day": d, "flying_hours_per_day": 1.0} for d in days]}
        )
    assert error.value.errors()[0]["type"] == kind


def test_item_names_must_differ():
    with pytest.raises(ValidationError, match="repeated: x"):
        DepotSingleBaseMultiLRUFlyingProgramRawInput(
            items=[raw_item(), raw_item()],
            flying_program=[FlyingPeriodRawInput(from_day=0, flying_hours_per_day=1.0)],
            evaluation_day=0,
            number_of_systems=1,
        )


def test_resolve_fills_horizons_and_cost_cap_and_reads_the_approximation_in_any_case():
    raw = DepotSingleBaseMultiLRUFlyingProgramRawInput.model_validate(EXAMPLE.model_dump() | {"approximation": " METRIC "})
    params = resolve(raw)

    assert params.approximation == "metric"
    assert [item.max_stock_level for item in params.items] == [60, 46, 38, 44]
    assert params.cost_cap == sum(item.max_stock_level * item.unit_cost for item in params.items)
    hydraulic = params.items[2]
    assert (hydraulic.base_repair_time, hydraulic.order_and_ship_time) == (2, 7)


def test_the_example_round_trips_through_its_sheets():
    spec = get_model(NAME)
    frames = spec.tabular.to_frames(EXAMPLE)

    assert set(frames) == {"items", "flying_program", "settings"}
    assert len(frames["flying_program"]) == 3
    assert spec.tabular.from_frames(frames) == EXAMPLE


def test_a_bad_period_is_located_on_the_flying_program_sheet():
    spec = get_model(NAME)
    frames = spec.tabular.to_frames(EXAMPLE)
    frames["flying_program"].loc[1, "flying_hours_per_day"] = -1.0

    with pytest.raises(TabularInputError) as error:
        spec.tabular.from_frames(frames)
    (problem,) = error.value.problems
    assert (problem.sheet, problem.row, problem.column) == ("flying_program", 1, "flying_hours_per_day")


def test_plots_return_figures():
    table = analytic_shopping_list(small())

    assert plot_availability_curve(table).axes
    assert plot_efficient_curve(table).axes
    assert [line.get_label() for line in plot_stock_levels_by_item(table).axes[0].get_lines()] == ["a", "b"]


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
    baskets = basket_for_availability_targets(table, raw_input.number_of_systems, [0.80, 0.90, 0.95])

    output_dir = write_end_to_end_outputs(
        NAME,
        raw_input=pd.DataFrame([item.model_dump() for item in raw_input.items]).assign(
            **raw_input.model_dump(exclude={"items", "flying_program"}),
            flying_program=str([period.model_dump() for period in raw_input.flying_program]),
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

    assert (baskets.filter(like="stock_level") > 0).all().all()
    for name in ("input.csv", "outputs.xlsx", "availability_curve.png", "efficient_curve.png", "stock_levels_by_item.png"):
        assert (output_dir / name).exists()
