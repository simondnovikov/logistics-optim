import itertools
import math

import pandas as pd
import pytest
from e2e_helpers import write_end_to_end_outputs
from single_site_single_lru_multi_sru_cases import small

from logistics_optim.models.single_site_multi_lru import efficient_solutions
from logistics_optim.models.single_site_single_lru import compute as model_1_compute
from logistics_optim.models.single_site_single_lru_multi_sru import (
    EXAMPLE,
    SRU,
    SingleSiteSingleLRUMultiSRUInput,
    analytic_efficient_curve,
    basket_for_availability_targets,
    compute,
    efficient_curve,
    lru_spares_within,
    lru_table,
    max_sru_stock,
    postcheck,
    resolve,
    restricted_curves,
    sru_solutions,
    sru_tables,
)
from logistics_optim.models.single_site_single_lru_multi_sru.plots import (
    plot_efficient_curve,
    plot_stock_levels_by_item,
)


def poisson_pmf(mean: float, k: int) -> float:
    return math.exp(k * math.log(mean) - mean - math.lgamma(k + 1))


def negative_binomial_pmf(mean: float, ratio: float, k: int) -> float:
    """Number of failures before r = mean / (ratio - 1) successes of
    probability 1 / ratio: mean `mean`, variance `ratio * mean`."""
    r = mean / (ratio - 1)
    return math.exp(
        math.lgamma(k + r) - math.lgamma(r) - math.lgamma(k + 1) - r * math.log(ratio) + k * math.log1p(-1 / ratio)
    )


def tail_moments(pmf, s: int, terms: int = 400) -> tuple[float, float]:
    """E[(X - s)+] and Var[(X - s)+], summed term by term."""
    ks = range(s + 1, s + terms)
    ebo = sum((k - s) * pmf(k) for k in ks)
    second = sum((k - s) ** 2 * pmf(k) for k in ks)
    return ebo, second - ebo**2


def direct_sru_moments(params: SingleSiteSingleLRUMultiSRUInput, stock: tuple[int, ...]) -> tuple[float, float]:
    """(4.1)-(4.2): the SRUs' Poisson backorders' means and variances, summed directly."""
    moments = [
        tail_moments(lambda k, m=sru.demand_rate * sru.repair_turnaround_time: poisson_pmf(m, k), s)
        for sru, s in zip(params.srus, stock, strict=True)
    ]
    return sum(m[0] for m in moments), sum(m[1] for m in moments)


def direct_lru_pmf(params: SingleSiteSingleLRUMultiSRUInput, stock: tuple[int, ...]):
    """The LRU's pipeline pmf from (4.3)-(4.4): Poisson under METRIC or with
    no SRU stock (4.7), else negative binomial."""
    ebo, vbo = direct_sru_moments(params, stock)
    in_repair = sum(sru.demand_rate for sru in params.srus) * params.repair_turnaround_time_sru_in_stock
    mean, variance = in_repair + ebo, in_repair + vbo
    if params.approximation == "metric" or not any(stock):
        return lambda k: poisson_pmf(mean, k)
    return lambda k: negative_binomial_pmf(mean, variance / mean, k)


def direct_lru_ebo(params: SingleSiteSingleLRUMultiSRUInput, lru_stock: int, stock: tuple[int, ...]) -> float:
    """EBO_0(s_0, s) from the pipeline's pmf summed directly."""
    return tail_moments(direct_lru_pmf(params, stock), lru_stock)[0]


def stock_of(row: pd.Series, params: SingleSiteSingleLRUMultiSRUInput) -> tuple[int, ...]:
    return tuple(int(row[f"stock_level_{sru.sru_name}"]) for sru in params.srus)


def test_sru_tables_are_each_srus_poisson_pipeline():
    params = small()
    tables = sru_tables(params)

    for sru in params.srus:
        table = tables[sru.sru_name]
        # one row past what the cap allows, so the step crossing it is generated
        assert list(table.index) == list(range(max_sru_stock(params)[sru.sru_name] + 2))
        last = table.index[-1]
        for s in table.index:
            ebo, vbo = tail_moments(lambda k, m=sru.demand_rate * sru.repair_turnaround_time: poisson_pmf(m, k), s)
            # the row past the cap, never read, carries a little more recursion residue
            assert table.loc[s, "expected_backorders"] == pytest.approx(ebo, rel=1e-12, abs=1e-14 if s == last else 2e-15)
            # the variance's recursion leaves a residue some ten times the expected backorders'
            assert table.loc[s, "backorder_variance"] == pytest.approx(vbo, rel=1e-8, abs=3e-14)


def test_sru_solutions_are_model_2s_allocation_while_within_the_cost_cap():
    params = small()
    solutions = sru_solutions(params)
    allocation = efficient_solutions(sru_tables(params), params.cost_cap)

    columns = ["stock_level_a", "stock_level_b"]
    pd.testing.assert_frame_equal(
        solutions[columns].reset_index(drop=True), allocation[columns].iloc[: len(solutions)].reset_index(drop=True)
    )
    assert (solutions["cumulative_cost"] <= params.cost_cap).all()
    assert len(solutions) == len(allocation) or allocation["cumulative_cost"].iloc[len(solutions)] > params.cost_cap
    for _, row in solutions.iterrows():
        ebo, vbo = direct_sru_moments(params, stock_of(row, params))
        assert row["cumulative_cost"] == row["stock_level_a"] * 1.0 + row["stock_level_b"] * 2.0
        assert row["expected_backorders"] == pytest.approx(ebo, rel=1e-12, abs=1e-14)
        assert row["backorder_variance"] == pytest.approx(vbo, rel=1e-8, abs=1e-13)


def source_sru_sequence(params: SingleSiteSingleLRUMultiSRUInput) -> list[tuple[int, ...]]:
    """The source's step 1 written out: starting from no SRU stock, buy the
    SRU with the largest P(X_i > s_i) / c_i (the first of equal ones), until
    the next stock costs more than the cap."""
    stock = [0] * len(params.srus)
    sequence = [tuple(stock)]
    while True:
        quotients = [
            sum(poisson_pmf(sru.demand_rate * sru.repair_turnaround_time, k) for k in range(s + 1, s + 400)) / sru.unit_price
            for sru, s in zip(params.srus, stock, strict=True)
        ]
        best = quotients.index(max(quotients))
        stock[best] += 1
        if sum(sru.unit_price * s for sru, s in zip(params.srus, stock, strict=True)) > params.cost_cap:
            return sequence
        sequence.append(tuple(stock))


def near_the_cap() -> SingleSiteSingleLRUMultiSRUInput:
    return SingleSiteSingleLRUMultiSRUInput(
        unit_price=10.0,
        repair_turnaround_time_sru_in_stock=1.0,
        srus=[
            SRU(sru_name="a", demand_rate=1.0, repair_turnaround_time=5.0, unit_price=3.0),
            SRU(sru_name="b", demand_rate=0.1, repair_turnaround_time=1.0, unit_price=1.0),
        ],
        cost_cap=7.0,
    )


@pytest.mark.parametrize(
    "params",
    [small(), small(lru_cost=2.0, cost_cap=8.0), small(cost_cap=30.0), near_the_cap()],
    ids=["small", "small_cap_8", "small_cap_30", "near_the_cap"],
)
def test_sru_solutions_are_the_sources_sequence_up_to_the_cap(params):
    solutions = sru_solutions(params)

    assert [stock_of(row, params) for _, row in solutions.iterrows()] == source_sru_sequence(params)


def test_near_the_cap_the_sequence_ends_where_the_next_step_crosses_it():
    """a's third unit (cost 9) crosses the cap of 7: the sequence ends at
    (2, 0), rather than skipping a for a unit of the cheaper b."""
    params = near_the_cap()

    assert [stock_of(row, params) for _, row in sru_solutions(params).iterrows()] == [(0, 0), (1, 0), (2, 0)]
    table = analytic_efficient_curve(params)
    assert set(table["sru_step"]) == {0, 1, 2}


@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_every_point_is_the_lru_backorders_of_its_stocks(approximation):
    params = small(approximation)
    table = analytic_efficient_curve(params)

    for solution, row in table.iterrows():
        stock = stock_of(row, params)
        direct = direct_lru_ebo(params, int(row["stock_level_item"]), stock)
        assert row["expected_backorders"] == pytest.approx(direct, rel=1e-9, abs=1e-14), solution
        assert row["cumulative_cost"] == 3.0 * row["stock_level_item"] + 1.0 * stock[0] + 2.0 * stock[1]


def test_the_points_are_every_lru_stock_on_every_efficient_sru_solution():
    params = small()
    table = analytic_efficient_curve(params)
    solutions = sru_solutions(params)

    expected = {
        (lru, *stock_of(row, params))
        for _, row in solutions.iterrows()
        for lru in range(lru_spares_within(params, row["cumulative_cost"]) + 1)
    }
    points = [(int(row["stock_level_item"]), *stock_of(row, params)) for _, row in table.iterrows()]
    assert sorted(points) == sorted(expected)
    assert table["cumulative_cost"].is_monotonic_increasing
    assert table.index.name == "solution" and list(table.index) == list(range(len(table)))


def test_the_lru_pipeline_has_the_mean_and_variance_of_4_3_and_4_4():
    params = small()
    lam_0 = 0.8

    table, distribution = lru_table(params, 0.7, 1.9, 30, sru_stocked=True)

    assert distribution == "negative binomial"
    mean, ratio = lam_0 * 1.0 + 0.7, (lam_0 * 1.0 + 1.9) / (lam_0 * 1.0 + 0.7)
    for s in (0, 1, 4, 10):
        expected = tail_moments(lambda k: negative_binomial_pmf(mean, ratio, k), s)[0]
        assert table.loc[s, "expected_backorders"] == pytest.approx(expected, rel=1e-9, abs=1e-14)


def test_vari_metric_is_metric_when_no_sru_is_stocked():
    vari = analytic_efficient_curve(small("vari-metric"))
    metric = analytic_efficient_curve(small("metric"))

    unstocked = vari[vari["sru_step"] == 0].reset_index(drop=True)
    pd.testing.assert_frame_equal(unstocked, metric[metric["sru_step"] == 0].reset_index(drop=True))
    assert (unstocked["lru_distribution"] == "poisson").all()
    # (4.7): with no SRU stock the mean is lambda_0 T_0 + sum of lambda_i T_i
    assert unstocked.loc[0, "expected_backorders"] == pytest.approx(0.8 * 1.0 + 0.5 * 2.0 + 0.3 * 4.0)
    stocked = vari[vari["sru_step"] > 0]
    assert (stocked["lru_distribution"] == "negative binomial").all()
    assert not stocked["expected_backorders"].equals(metric[metric["sru_step"] > 0]["expected_backorders"])


def all_points(params: SingleSiteSingleLRUMultiSRUInput) -> dict[tuple[int, ...], tuple[float, float]]:
    """Every stock of the LRU and the SRUs within the cost cap: (cost, EBO_0)."""
    costs = [sru.unit_price for sru in params.srus]
    points = {}
    for stock in itertools.product(*[range(math.floor(params.cost_cap / c) + 1) for c in costs]):
        sru_cost = sum(c * s for c, s in zip(costs, stock, strict=True))
        if sru_cost > params.cost_cap:
            continue
        for lru in range(math.floor((params.cost_cap - sru_cost) / params.unit_price) + 1):
            points[(lru, *stock)] = (sru_cost + params.unit_price * lru, direct_lru_ebo(params, lru, stock))
    return points


def on_southwest_boundary(points: list[tuple[float, float]], x: float, y: float) -> bool:
    """(x, y) lies on the southwestern boundary of the convex hull of
    `points`: no dearer than the cheapest lowest point, no other point at
    its cost lower, and on or below every segment between a point to its
    left and one to its right."""
    lowest = min(py for _, py in points)
    end = min(px for px, py in points if py == lowest)
    if x > end or any(px == x and py < y for px, py in points):
        return False
    return all(
        y <= ly + (ry - ly) * (x - lx) / (rx - lx) + 1e-12
        for lx, ly in points
        if lx < x
        for rx, ry in points
        if rx > x
    )


@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_efficient_flag_is_the_boundary_of_the_computed_points(approximation):
    table = analytic_efficient_curve(small(approximation, b_cost=2.0, lru_cost=2.0, cost_cap=8.0))
    points = list(zip(table["cumulative_cost"], table["expected_backorders"], strict=True))

    assert table["efficient"].tolist() == [on_southwest_boundary(points, x, y) for x, y in points]
    assert table["efficient"].iloc[0]


def test_points_repeated_on_two_curves_do_not_keep_later_points_efficient():
    """With no LRU repair time and an SRU costing what the LRU costs, a
    spare of either lowers the backorders alike, so many points occur on
    two curves; a point is efficient exactly when it lies on the boundary
    of all the points, whichever curve it is on."""
    params = SingleSiteSingleLRUMultiSRUInput(
        unit_price=1.0,
        repair_turnaround_time_sru_in_stock=0.0,
        srus=[SRU(sru_name="a", demand_rate=0.7, repair_turnaround_time=0.5, unit_price=1.0)],
        cost_cap=6.0,
        approximation="metric",
    )
    table = analytic_efficient_curve(params)
    points = list(zip(table["cumulative_cost"], table["expected_backorders"], strict=True))

    assert table.duplicated(["cumulative_cost", "expected_backorders"]).any()
    # above 1e-9 the reference's absolute tolerance of 1e-12 cannot blur two points at one cost
    resolved = table["expected_backorders"] > 1e-9
    reference = [on_southwest_boundary(points, x, y) for x, y in points]
    assert table.loc[resolved, "efficient"].tolist() == [r for r, keep in zip(reference, resolved) if keep]
    assert not (table["efficient"] & ~pd.Series(reference, index=table.index)).any()


@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_on_this_input_the_efficient_points_are_the_brute_force_boundary(approximation):
    """The source promises no more than that misses are rare in practice;
    on this input its heuristic finds every efficient solution, and the
    efficient points it marks are exactly those of the brute-force boundary
    that it computed."""
    params = small(approximation)
    table = analytic_efficient_curve(params)
    brute = all_points(params)
    every = list(brute.values())

    on_boundary = {key for key, (x, y) in brute.items() if on_southwest_boundary(every, x, y)}
    found = {(int(row["stock_level_item"]), *stock_of(row, params)) for _, row in table[table["efficient"]].iterrows()}
    assert found == on_boundary


def test_the_heuristic_can_miss_an_efficient_solution():
    """The source's risk, kept as a pinned case: with b at 2 and a at 1,
    Model 2's marginal allocation buys b before a second a, so the SRU stock
    (2 a, 0 b) is not one of the efficient SRU solutions; the stock (3 LRU,
    2 a, 0 b), a vertex of the brute-force boundary, is never computed, and
    the curve marks a point efficient that lies above that boundary."""
    params = small(lru_cost=2.0, cost_cap=8.0)
    table = analytic_efficient_curve(params)
    brute = all_points(params)
    every = list(brute.values())

    computed = {(int(row["stock_level_item"]), *stock_of(row, params)) for _, row in table.iterrows()}
    missed = {key for key, (x, y) in brute.items() if on_southwest_boundary(every, x, y)} - computed
    assert missed == {(3, 2, 0)}
    above = [
        solution
        for solution, row in table[table["efficient"]].iterrows()
        if not on_southwest_boundary(every, row["cumulative_cost"], row["expected_backorders"])
    ]
    assert len(above) == 1


def test_efficient_curve_sorts_by_cost_then_backorders_and_marks_edge_points():
    first = pd.DataFrame({"sru_step": 0, "cumulative_cost": [0.0, 2.0, 4.0], "expected_backorders": [3.0, 2.0, 1.0]})
    second = pd.DataFrame({"sru_step": 1, "cumulative_cost": [1.0, 2.0, 3.0], "expected_backorders": [2.9, 1.5, 1.0]})

    table = efficient_curve([first, second])

    assert table["cumulative_cost"].tolist() == [0.0, 1.0, 2.0, 2.0, 3.0, 4.0]
    assert table["expected_backorders"].tolist() == [3.0, 2.9, 1.5, 2.0, 1.0, 1.0]
    # (1, 2.9) lies above the segment from (0, 3) to (2, 1.5); (3, 1) is the first lowest point
    assert table["efficient"].tolist() == [True, False, True, False, True, False]
    edge = pd.DataFrame({"sru_step": 0, "cumulative_cost": [0.0, 1.0, 2.0], "expected_backorders": [2.0, 1.0, 0.0]})
    assert efficient_curve([edge])["efficient"].tolist() == [True, True, True]


def test_example_needs_stock_of_the_lru_and_every_sru_for_the_lowest_target():
    params = resolve(EXAMPLE)
    table = analytic_efficient_curve(params)

    lowest = basket_for_availability_targets(table, [0.80]).iloc[0]

    assert lowest["stock_level_engine"] > 0
    assert all(lowest[f"stock_level_{sru.sru_name}"] > 0 for sru in params.srus)


def test_availability_baskets_are_the_cheapest_solution_meeting_each_target():
    params = resolve(EXAMPLE)
    table = analytic_efficient_curve(params)

    baskets = basket_for_availability_targets(table, [0.8, 0.9, 0.95])

    for target, row in baskets.iterrows():
        meets = table[1 - table["expected_backorders"] / 24 >= target]
        assert row["solution"] == meets.index[0]
        assert row["cumulative_cost"] == meets["cumulative_cost"].min()
        assert row["achieved_availability"] == table.loc[row["solution"], "availability"]
    assert "stock_level" not in baskets.columns
    assert baskets["cumulative_cost"].is_monotonic_increasing


@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_availability_is_the_expected_share_of_systems_up_summed_directly(approximation):
    params = small(approximation).model_copy(update={"number_of_systems": 2})

    table = analytic_efficient_curve(params)

    for solution, row in table.iterrows():
        pmf, lru_stock = direct_lru_pmf(params, stock_of(row, params)), int(row["stock_level_item"])
        down = sum(min(k - lru_stock, 2) * pmf(k) for k in range(lru_stock + 1, lru_stock + 400))
        assert row["availability"] == pytest.approx(1 - down / 2, rel=1e-9, abs=1e-14), solution
    assert table["availability"].between(0, 1).all()
    assert (table["availability"] > 1 - table["expected_backorders"] / 2 + 0.05).any()
    assert "availability" not in analytic_efficient_curve(small(approximation)).columns


def test_availability_at_raised_precision_agrees_with_doubles():
    params = small().model_copy(update={"number_of_systems": 2})

    doubles = analytic_efficient_curve(params)
    raised = analytic_efficient_curve(params, raised_precision=True)

    assert raised["availability"].dtype == float
    assert raised["availability"].tolist() == pytest.approx(doubles["availability"].tolist(), abs=1e-13)


def test_raised_precision_agrees_with_doubles():
    params = small()

    doubles = analytic_efficient_curve(params)
    raised = analytic_efficient_curve(params, raised_precision=True)

    assert raised["expected_backorders"].dtype == float
    assert raised["expected_backorders"].tolist() == pytest.approx(doubles["expected_backorders"].tolist(), abs=1e-13)
    assert [check.level for check in postcheck(params, raised, raised_precision=True)] == ["info"]


@pytest.mark.parametrize("raised_precision", [False, True])
def test_deep_sru_stocks_leave_no_residue(raised_precision):
    # the recursions and running totals of doubles ended below zero here
    params = resolve(EXAMPLE).model_copy(update={"cost_cap": 1_500_000.0})

    table = analytic_efficient_curve(params, raised_precision=raised_precision)

    # the example's cheapest row has more expected backorders than systems, but not more systems down
    assert table.loc[0, "expected_backorders"] > params.number_of_systems
    assert [check.level for check in postcheck(params, table, raised_precision=raised_precision)] == ["info"]


def test_sru_backorders_too_few_to_move_the_ratio_as_a_double_still_give_the_negative_binomial():
    # against 160 LRUs in repair the deepest SRU stocks leave a variance over the mean of exactly 1 as a
    # double; its excess over 1 is carried apart, so the distribution is still the one the source names
    params = small(lru_time=200.0, cost_cap=60.0)

    table = analytic_efficient_curve(params)

    mean = 160 + table["sru_expected_backorders"]
    stocked = table[["stock_level_a", "stock_level_b"]].gt(0).any(axis=1)
    assert ((160 + table["sru_backorder_variance"]) / mean == 1)[stocked].any()
    assert (table["lru_distribution"][stocked] == "negative binomial").all()
    assert [check.level for check in postcheck(params, table)] == ["info"]


@pytest.mark.parametrize("cost_cap", [3.0, 12.0, 60.0])
@pytest.mark.parametrize("lru_time", [0.0, 0.01, 40.0])
def test_the_bounds_work_counts_with_hold_at_every_sru_solution(cost_cap, lru_time):
    params = small(lru_time=lru_time, cost_cap=cost_cap)
    params = params.model_copy(
        update={"srus": [sru.model_copy(update={"repair_turnaround_time": 20 * sru.repair_turnaround_time}) for sru in params.srus]}
    )
    least, ratio = compute.lru_pipeline_bounds(params)

    solutions = sru_solutions(params)
    means = 0.8 * lru_time + solutions["expected_backorders"]
    excesses = (solutions["backorder_variance"] - solutions["expected_backorders"]) / means

    assert (means >= least * (1 - 1e-12)).all()
    assert (1 + excesses <= ratio).all() and excesses.max() > 0.01


def test_identical_srus_share_a_table_computed_once(monkeypatch):
    params = small().model_copy(
        update={
            "srus": [
                SRU(sru_name="a", demand_rate=0.5, repair_turnaround_time=2.0, unit_price=1.0),
                SRU(sru_name="b", demand_rate=0.5, repair_turnaround_time=2.0, unit_price=1.0),
            ]
        }
    )
    computed = []
    original = model_1_compute.backorder_columns
    monkeypatch.setattr(
        model_1_compute,
        "backorder_columns",
        lambda given, **keywords: (computed.append(given.item_name), original(given, **keywords))[1],
    )

    tables = compute.sru_tables(params)

    assert computed == ["a"]
    assert tables["a"]["expected_backorders"].tolist() == tables["b"]["expected_backorders"].tolist()


def test_with_no_lru_repair_time_the_pipeline_holds_only_sru_backorders():
    params = small(lru_time=0.0)

    table = analytic_efficient_curve(params)

    for solution, row in table.iterrows():
        direct = direct_lru_ebo(params, int(row["stock_level_item"]), stock_of(row, params))
        assert row["expected_backorders"] == pytest.approx(direct, rel=1e-9, abs=1e-14), solution
    assert table.loc[0, "expected_backorders"] == pytest.approx(0.5 * 2.0 + 0.3 * 4.0)
    assert [check.level for check in postcheck(params, table)] == ["info"]


@pytest.mark.parametrize("raised_precision", [False, True])
def test_from_least_stocks_step_1_starts_at_them_and_pays_for_what_is_above(raised_precision):
    params = small(b_cost=1.5, cost_cap=6.0)
    least = {"b": 3}

    table = sru_solutions(params, raised_precision=raised_precision, least_stocks=least)

    stocks = [stock_of(row, params) for _, row in table.iterrows()]
    assert stocks[0] == (0, 3) and len(stocks) > 4
    assert all(b >= 3 for _, b in stocks)
    assert table["cumulative_cost"].tolist() == [a * 1.0 + (b - 3) * 1.5 for a, b in stocks]
    for stock, (_, row) in zip(stocks, table.iterrows(), strict=True):
        ebo, vbo = direct_sru_moments(params, stock)
        assert float(row["expected_backorders"]) == pytest.approx(ebo, rel=1e-9)
        assert float(row["backorder_variance"]) == pytest.approx(vbo, rel=1e-8)
        # no cheaper split of the SRU spares bought has fewer backorders
        cost = row["cumulative_cost"]
        others = [(a, b) for a in range(7) for b in range(3, 8) if a + (b - 3) * 1.5 <= cost]
        assert ebo <= min(direct_sru_moments(params, other)[0] for other in others) + 1e-12
    assert table["cumulative_cost"].iloc[-1] <= 6.0
    # from no stock SRU b is not bought that far for the same money
    free = sru_solutions(params)
    assert (free.loc[free["cumulative_cost"] >= 4.5, "stock_level_b"] < 3).any()


def test_least_stocks_of_none_change_nothing_in_step_1():
    params = small()
    pd.testing.assert_frame_equal(sru_solutions(params, least_stocks={"a": 0, "b": 0}), sru_solutions(params), check_exact=True)
    base = compute.step_1_work(params, in_decimal=False)
    assert compute.step_1_work(params, in_decimal=False, least_stocks={"b": 0}) == base
    assert compute.step_1_work(params, in_decimal=False, least_stocks={"b": 4000}) > base
    with pytest.raises(ValueError, match="least_stocks names depot"):
        sru_solutions(params, least_stocks={"depot": 1})


def test_plots_return_figures():
    table = analytic_efficient_curve(small())

    assert plot_efficient_curve(table).axes
    assert [line.get_label() for line in plot_stock_levels_by_item(table).axes[0].get_lines()] == ["item", "a", "b"]


def test_stock_levels_plot_names_the_highest_on_the_efficient_curve():
    levels = {f"sru_{i}": [0, 2, 2, 3] for i in range(10)}
    table = pd.DataFrame(
        {"cumulative_cost": [0.0, 10.0, 20.0, 30.0], "efficient": [True, True, False, True]}
        | {f"stock_level_{name}": stock for name, stock in {"off_curve": [0, 1, 9, 1], **levels}.items()}
    )
    ax = plot_stock_levels_by_item(table).axes[0]

    assert [text.get_text() for text in ax.get_legend().get_texts()] == [*levels, "1 other"]
    assert [list(line.get_ydata()) for line in ax.get_lines()] == [[0, 2, 3]] * 10 + [[0, 1, 1]]
    assert ax.get_title() == "Stock levels of the LRU and its SRUs on the efficient curve"


@pytest.mark.parametrize("raised_precision", [False, True])
def test_from_the_pipelines_means_every_row_is_a_stock_with_no_less_anywhere_at_its_cost_and_backorders(raised_precision):
    # 2.4 LRUs in repair, 1 and 1.2 SRUs, for 2 x 3 + 1 + 2
    params = small(lru_time=3.0, cost_cap=17.0)
    above = {
        (2 + lru, 1 + a, 1 + b): (9.0 + 3 * lru + a + 2 * b, direct_lru_ebo(params, 2 + lru, (1 + a, 1 + b)))
        for lru, a, b in itertools.product(range(3), range(9), range(5))
        if 3 * lru + a + 2 * b <= 8
    }

    table = analytic_efficient_curve(
        params.model_copy(update={"start_at_pipeline_mean": True}), raised_precision=raised_precision
    )

    stocks = [(int(row["stock_level_item"]), *stock_of(row, params)) for _, row in table.iterrows()]
    assert stocks[0] == (2, 1, 1) and table["cumulative_cost"].iloc[0] == 9.0 and len(set(stocks)) > 5
    for stock, (_, row) in zip(stocks, table.iterrows(), strict=True):
        cost, ebo = above[stock]
        assert (row["cumulative_cost"], row["expected_backorders"]) == (cost, pytest.approx(ebo, rel=1e-9))


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: raw -> resolve -> SRU tables, the efficient SRU
    solutions, the LRU's curve for each and the efficient curve -> outputs,
    written to real files for hand inspection."""
    raw_input = EXAMPLE
    params = resolve(raw_input)
    table = analytic_efficient_curve(params)
    baskets = basket_for_availability_targets(
        table, availability_targets=[0.80, 0.90, 0.95]
    )
    lowest_step = int(baskets["sru_step"].iloc[0])

    output_dir = write_end_to_end_outputs(
        "single_site_single_lru_multi_sru",
        raw_input=pd.DataFrame([sru.model_dump() for sru in raw_input.srus]).assign(
            **{f"lru_{k}": v for k, v in raw_input.items[0].model_dump().items()},
            **raw_input.model_dump(exclude={"items", "srus"}),
        ),
        sheets={
            "efficient_curve": table,
            "availability_targets": baskets,
            "sru_solutions": sru_solutions(params),
            f"sru_step_{lowest_step}": list(restricted_curves(params))[lowest_step],
        },
        figures={
            "efficient_curve": plot_efficient_curve(table),
            "stock_levels_by_item": plot_stock_levels_by_item(table),
        },
    )

    for name in ("input.csv", "outputs.xlsx", "efficient_curve.png", "stock_levels_by_item.png"):
        assert (output_dir / name).exists()
